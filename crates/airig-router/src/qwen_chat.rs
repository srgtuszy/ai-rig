use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt;

#[derive(Clone, Debug)]
pub struct QwenPromptOptions {
    pub enable_thinking: bool,
    pub reasoning_effort: String,
    pub preserve_thinking: bool,
    pub tools: Vec<Value>,
}

impl Default for QwenPromptOptions {
    fn default() -> Self {
        Self {
            enable_thinking: true,
            reasoning_effort: "xhigh".to_owned(),
            preserve_thinking: true,
            tools: Vec::new(),
        }
    }
}

/// Returns `true` when the request uses OpenAI tool-calling, thinking/reasoning,
/// developer/tool roles, or multi-part content arrays that require full Qwen3.8
/// GGUF `chat_template` formatting and `<think>`/`<tool_call>` output parsing.
/// Simple legacy chat requests return `false` to preserve exact `airig-ctl bench`
/// behavior.
pub fn is_rich_openai_request(req: &Value) -> bool {
    if req
        .get("tools")
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty())
    {
        return true;
    }
    if req.get("enable_thinking").is_some()
        || req.get("reasoning_effort").is_some()
        || req.get("chat_template_kwargs").is_some()
    {
        return true;
    }
    if let Some(msgs) = req.get("messages").and_then(|v| v.as_array()) {
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if matches!(role, "developer" | "tool") {
                return true;
            }
            if m.get("tool_calls")
                .and_then(|v| v.as_array())
                .is_some_and(|a| !a.is_empty())
            {
                return true;
            }
            if m.get("reasoning_content").and_then(|v| v.as_str()).is_some()
                || m.get("reasoning").and_then(|v| v.as_str()).is_some()
                || m.get("reasoning_text").and_then(|v| v.as_str()).is_some()
            {
                return true;
            }
            if m.get("content").is_some_and(|v| v.is_array()) {
                return true;
            }
        }
    }
    false
}

pub fn extract_qwen_options(req: &Value) -> QwenPromptOptions {
    extract_qwen_options_for_model(req, false, false)
}

pub fn extract_qwen_options_for_model(
    req: &Value,
    has_grammar: bool,
    is_qwen4: bool,
) -> QwenPromptOptions {
    let kwargs = req.get("chat_template_kwargs");
    let explicit_enable = req
        .get("enable_thinking")
        .or_else(|| kwargs.and_then(|k| k.get("enable_thinking")))
        .or_else(|| req.pointer("/extra_body/enable_thinking"))
        .or_else(|| req.pointer("/extra_body/chat_template_kwargs/enable_thinking"))
        .and_then(|v| v.as_bool());

    let default_effort = if is_qwen4 { "high" } else { "xhigh" };
    let raw_effort_opt = req
        .get("reasoning_effort")
        .or_else(|| req.pointer("/reasoning/effort"))
        .or_else(|| req.pointer("/extra_body/reasoning_effort"))
        .or_else(|| kwargs.and_then(|k| k.get("reasoning_effort")))
        .or_else(|| req.pointer("/extra_body/chat_template_kwargs/reasoning_effort"))
        .and_then(|v| v.as_str());
    let raw_effort = raw_effort_opt
        .unwrap_or(default_effort)
        .trim()
        .to_ascii_lowercase();
    let explicit_zero_budget = req
        .get("thinking_budget_tokens")
        .or_else(|| req.get("thinking_budget"))
        .or_else(|| req.get("thinking_token_budget"))
        .or_else(|| req.get("reasoning_budget_tokens"))
        .or_else(|| req.pointer("/extra_body/thinking_budget_tokens"))
        .or_else(|| req.pointer("/extra_body/thinking_budget"))
        .and_then(|v| v.as_i64())
        == Some(0);
    let enable_thinking = match explicit_enable {
        Some(b) => b,
        None => {
            raw_effort != "off"
                && raw_effort != "none"
                && !has_grammar
                && !explicit_zero_budget
        }
    };
    let reasoning_effort = if !enable_thinking {
        "off".to_owned()
    } else {
        match raw_effort.as_str() {
            "low" | "minimal" => "low".to_owned(),
            "medium" => if is_qwen4 { "high" } else { "medium" }.to_owned(),
            "high" => "high".to_owned(),
            "xhigh" => "xhigh".to_owned(),
            "" => default_effort.to_owned(),
            _ => default_effort.to_owned(),
        }
    };

    let preserve_thinking = req
        .get("preserve_thinking")
        .or_else(|| kwargs.and_then(|k| k.get("preserve_thinking")))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let tool_choice_none = req
        .get("tool_choice")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("none"));
    let tools = if tool_choice_none {
        Vec::new()
    } else {
        req.get("tools")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default()
    };

    QwenPromptOptions {
        enable_thinking,
        reasoning_effort,
        preserve_thinking,
        tools,
    }
}

pub fn render_message_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if item.get("type").and_then(|v| v.as_str()) == Some("airig_vision_span")
                    && let Some(ph) = item.get("placeholder").and_then(|v| v.as_str())
                {
                    out.push_str(ph);
                } else if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    out.push_str(t);
                } else if item.get("image").is_some()
                    || item.get("image_url").is_some()
                    || item.get("type").and_then(|v| v.as_str()) == Some("image")
                {
                    out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                } else if item.get("video").is_some()
                    || item.get("video_url").is_some()
                    || matches!(
                        item.get("type").and_then(|v| v.as_str()),
                        Some("video" | "video_url")
                    )
                {
                    out.push_str("<|vision_start|><|video_pad|><|vision_end|>");
                } else if item.get("audio").is_some()
                    || item.get("audio_url").is_some()
                    || matches!(
                        item.get("type").and_then(|v| v.as_str()),
                        Some("audio" | "audio_url")
                    )
                {
                    out.push_str("<|audio_start|><|audio_pad|><|audio_end|>");
                }
            }
            out
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

struct OrderedObjectVisitor;

impl<'de> Visitor<'de> for OrderedObjectVisitor {
    type Value = Vec<(String, Value)>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut pairs = Vec::new();
        while let Some((k, v)) = map.next_entry::<String, Value>()? {
            pairs.push((k, v));
        }
        Ok(pairs)
    }
}

pub(crate) fn parse_ordered_json_object_str(raw: &str) -> Option<Vec<(String, Value)>> {
    let mut de = serde_json::Deserializer::from_str(raw.trim());
    de.deserialize_map(OrderedObjectVisitor).ok()
}

pub(crate) fn serialize_ordered_json_object(pairs: &[(String, Value)]) -> String {
    let mut out = String::from("{");
    for (idx, (k, v)) in pairs.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        if let Ok(ks) = serde_json::to_string(k) {
            out.push_str(&ks);
        } else {
            out.push('"');
            out.push_str(k);
            out.push('"');
        }
        out.push(':');
        if let Ok(vs) = serde_json::to_string(v) {
            out.push_str(&vs);
        } else {
            out.push_str("null");
        }
    }
    out.push('}');
    out
}

const TOOL_CALL_REMINDER: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// Exact Rust implementation of the `Qwen3.8-Flash-Next` GGUF `tokenizer.chat_template`.
pub fn format_qwen38_prompt(
    messages: &[Value],
    opts: &QwenPromptOptions,
    add_generation_prompt: bool,
) -> String {
    let mut num_sys = 0usize;
    let mut merged_system = String::new();
    for (i, msg) in messages.iter().enumerate() {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if num_sys == i && matches!(role, "system" | "developer") {
            let sys_content = render_message_text(msg.get("content").unwrap_or(&Value::Null))
                .trim()
                .to_owned();
            if !sys_content.is_empty() {
                if !merged_system.is_empty() {
                    merged_system.push('\n');
                }
                merged_system.push_str(&sys_content);
            }
            num_sys += 1;
        }
    }

    let reasoning_instructions = if opts.enable_thinking {
        match opts.reasoning_effort.as_str() {
            "xhigh" | "high" => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            "low" | "minimal" => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
            _ => "",
        }
    } else {
        ""
    };

    let mut out = String::with_capacity(4096);

    if !opts.tools.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for tool in &opts.tools {
            out.push('\n');
            out.push_str(&tool.to_string());
        }
        out.push_str("\n</tools>");
        out.push_str(TOOL_CALL_REMINDER);
        if !merged_system.is_empty() {
            out.push_str("\n\n");
            out.push_str(&merged_system);
        }
        out.push_str("<|im_end|>\n");
    } else if !merged_system.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str(&merged_system);
        out.push_str("<|im_end|>\n");
    } else if !reasoning_instructions.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(reasoning_instructions);
        out.push_str("<|im_end|>\n");
    }

    let mut last_query_index = messages.len().saturating_sub(1);
    for (idx, msg) in messages.iter().enumerate().rev() {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "user" {
            let content = render_message_text(msg.get("content").unwrap_or(&Value::Null));
            let trimmed = content.trim();
            if !(trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>")) {
                last_query_index = idx;
                break;
            }
        }
    }

    for (idx, msg) in messages.iter().enumerate() {
        if idx < num_sys {
            continue;
        }
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let content_raw = render_message_text(msg.get("content").unwrap_or(&Value::Null));
        let content = content_raw.trim();

        match role {
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            "system" | "developer" => {
                // Gracefully emit mid-conversation system/developer messages as user notes
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning_raw = msg
                    .get("reasoning_content")
                    .or_else(|| msg.get("reasoning"))
                    .or_else(|| msg.get("reasoning_text"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let reasoning = reasoning_raw.trim();

                if opts.preserve_thinking || idx > last_query_index {
                    out.push_str("<|im_start|>assistant\n<think>\n");
                    out.push_str(reasoning);
                    out.push_str("\n</think>\n\n");
                    out.push_str(content);
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(content);
                }

                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for (tc_i, tc) in tcs.iter().enumerate() {
                        let func = tc.get("function").unwrap_or(tc);
                        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        if tc_i == 0 {
                            if !content.is_empty() {
                                out.push_str("\n\n<tool_call>\n<function=");
                            } else {
                                out.push_str("<tool_call>\n<function=");
                            }
                        } else {
                            out.push_str("\n<tool_call>\n<function=");
                        }
                        out.push_str(name);
                        out.push_str(">\n");

                        let arg_pairs: Vec<(String, Value)> = match func.get("arguments") {
                            Some(Value::String(s)) => {
                                parse_ordered_json_object_str(s).unwrap_or_default()
                            }
                            Some(Value::Object(map)) => {
                                map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
                            }
                            _ => Vec::new(),
                        };

                        for (arg_name, arg_val) in arg_pairs {
                            out.push_str("<parameter=");
                            out.push_str(&arg_name);
                            out.push_str(">\n");
                            match arg_val {
                                Value::String(s) => out.push_str(&s),
                                other => out.push_str(&other.to_string()),
                            }
                            out.push_str("\n</parameter>\n");
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_is_tool = idx > num_sys
                    && messages[idx - 1].get("role").and_then(|v| v.as_str()) == Some("tool");
                if !prev_is_tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(content);
                out.push_str("\n</tool_response>");
                let next_is_tool = idx + 1 < messages.len()
                    && messages[idx + 1].get("role").and_then(|v| v.as_str()) == Some("tool");
                if !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            _ => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if opts.enable_thinking {
            out.push_str("<think>\n");
        } else {
            out.push_str("<think>\n\n</think>\n\n");
        }
    }

    out
}

const QWEN4_TOOL_CALL_FOOTER: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

/// Exact Rust implementation of the `Qwen4-35B-A3B` GGUF `tokenizer.chat_template`.
pub fn format_qwen4_prompt(
    messages: &[Value],
    opts: &QwenPromptOptions,
    add_generation_prompt: bool,
) -> String {
    let effort = if !opts.enable_thinking || opts.reasoning_effort == "off" {
        "off"
    } else {
        match opts.reasoning_effort.as_str() {
            "low" | "minimal" => "low",
            "high" | "medium" => "high",
            "xhigh" => "xhigh",
            _ => "high",
        }
    };

    let mut out = String::with_capacity(4096);
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    if !opts.tools.is_empty() {
        out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for tool in &opts.tools {
            if tool.get("type").and_then(|v| v.as_str()) == Some("function")
                && tool.get("function").is_some()
            {
                out.push_str(&tool.to_string());
            } else if let Some(f) = tool.get("function") {
                out.push_str(&json!({"type": "function", "function": f}).to_string());
            } else {
                out.push_str(&json!({"type": "function", "function": tool}).to_string());
            }
            out.push('\n');
        }
        out.push_str(QWEN4_TOOL_CALL_FOOTER);
    }
    out.push_str("<|im_end|>\n");

    let mut last_user: isize = -1;
    if !opts.preserve_thinking {
        for (idx, msg) in messages.iter().enumerate() {
            if msg.get("role").and_then(|v| v.as_str()) == Some("user") {
                last_user = idx as isize;
            }
        }
    }

    for (idx, msg) in messages.iter().enumerate() {
        let raw_role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let role = if raw_role == "developer" {
            "system"
        } else {
            raw_role
        };
        let content_raw = render_message_text(msg.get("content").unwrap_or(&Value::Null));

        match role {
            "system" | "user" => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&content_raw);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = if !opts.preserve_thinking && (idx as isize) < last_user {
                    ""
                } else {
                    msg.get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .or_else(|| msg.get("reasoning_text"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                };
                let content = content_raw.trim();
                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(reasoning);
                out.push_str("</think>");
                out.push_str(content);

                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        let func = tc.get("function").unwrap_or(tc);
                        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        out.push_str("<tool_call>\n<function=");
                        out.push_str(name);
                        out.push_str(">\n");
                        let arg_pairs: Vec<(String, Value)> = match func.get("arguments") {
                            Some(Value::String(s)) => {
                                parse_ordered_json_object_str(s).unwrap_or_default()
                            }
                            Some(Value::Object(map)) => {
                                map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
                            }
                            _ => Vec::new(),
                        };
                        for (arg_name, arg_val) in arg_pairs {
                            out.push_str("<parameter=");
                            out.push_str(&arg_name);
                            out.push_str(">\n");
                            match arg_val {
                                Value::String(s) => out.push_str(&s),
                                other => out.push_str(&other.to_string()),
                            }
                            out.push_str("\n</parameter>\n");
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&content_raw);
                out.push_str("\n<|im_end|>\n");
            }
            _ => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&content_raw);
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }

    out
}

/// Format only the new tail messages + generation prompt for Qwen3.8 transcript delta caching
/// (without duplicating the leading system+tools header).
pub fn format_qwen38_tail_messages(
    messages: &[Value],
    opts: &QwenPromptOptions,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::with_capacity(1024);
    let mut last_query_index = messages.len().saturating_sub(1);
    for (idx, msg) in messages.iter().enumerate().rev() {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "user" {
            let content = render_message_text(msg.get("content").unwrap_or(&Value::Null));
            let trimmed = content.trim();
            if !(trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>")) {
                last_query_index = idx;
                break;
            }
        }
    }

    for (idx, msg) in messages.iter().enumerate() {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let content_raw = render_message_text(msg.get("content").unwrap_or(&Value::Null));
        let content = content_raw.trim();

        match role {
            "user" | "system" | "developer" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning_raw = msg
                    .get("reasoning_content")
                    .or_else(|| msg.get("reasoning"))
                    .or_else(|| msg.get("reasoning_text"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let reasoning = reasoning_raw.trim();

                if opts.preserve_thinking || idx > last_query_index {
                    out.push_str("<|im_start|>assistant\n<think>\n");
                    out.push_str(reasoning);
                    out.push_str("\n</think>\n\n");
                    out.push_str(content);
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(content);
                }

                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for (tc_i, tc) in tcs.iter().enumerate() {
                        let func = tc.get("function").unwrap_or(tc);
                        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        if tc_i == 0 {
                            if !content.is_empty() {
                                out.push_str("\n\n<tool_call>\n<function=");
                            } else {
                                out.push_str("<tool_call>\n<function=");
                            }
                        } else {
                            out.push_str("\n<tool_call>\n<function=");
                        }
                        out.push_str(name);
                        out.push_str(">\n");

                        let arg_pairs: Vec<(String, Value)> = match func.get("arguments") {
                            Some(Value::String(s)) => {
                                parse_ordered_json_object_str(s).unwrap_or_default()
                            }
                            Some(Value::Object(map)) => {
                                map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
                            }
                            _ => Vec::new(),
                        };

                        for (arg_name, arg_val) in arg_pairs {
                            out.push_str("<parameter=");
                            out.push_str(&arg_name);
                            out.push_str(">\n");
                            match arg_val {
                                Value::String(s) => out.push_str(&s),
                                other => out.push_str(&other.to_string()),
                            }
                            out.push_str("\n</parameter>\n");
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_is_tool = idx > 0
                    && messages[idx - 1].get("role").and_then(|v| v.as_str()) == Some("tool");
                if !prev_is_tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(content);
                out.push_str("\n</tool_response>");
                let next_is_tool = idx + 1 < messages.len()
                    && messages[idx + 1].get("role").and_then(|v| v.as_str()) == Some("tool");
                if !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            _ => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if opts.enable_thinking {
            out.push_str("<think>\n");
        } else {
            out.push_str("<think>\n\n</think>\n\n");
        }
    }
    out
}

/// Format new tail messages (including `user`, `tool`, `system`, `developer`, and `assistant`)
/// for Qwen 4 without duplicating the leading system+tools header.
pub fn format_qwen4_tail_messages(
    messages: &[Value],
    opts: &QwenPromptOptions,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::with_capacity(1024);
    let mut last_user: isize = -1;
    if !opts.preserve_thinking {
        for (idx, msg) in messages.iter().enumerate() {
            if msg.get("role").and_then(|v| v.as_str()) == Some("user") {
                last_user = idx as isize;
            }
        }
    }

    for (idx, msg) in messages.iter().enumerate() {
        let raw_role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let role = if raw_role == "developer" {
            "system"
        } else {
            raw_role
        };
        let content_raw = render_message_text(msg.get("content").unwrap_or(&Value::Null));

        match role {
            "system" | "user" => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&content_raw);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = if !opts.preserve_thinking && (idx as isize) < last_user {
                    ""
                } else {
                    msg.get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .or_else(|| msg.get("reasoning_text"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                };
                let content = content_raw.trim();
                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(reasoning);
                out.push_str("</think>");
                out.push_str(content);

                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        let func = tc.get("function").unwrap_or(tc);
                        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        out.push_str("<tool_call>\n<function=");
                        out.push_str(name);
                        out.push_str(">\n");
                        let arg_pairs: Vec<(String, Value)> = match func.get("arguments") {
                            Some(Value::String(s)) => {
                                parse_ordered_json_object_str(s).unwrap_or_default()
                            }
                            Some(Value::Object(map)) => {
                                map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
                            }
                            _ => Vec::new(),
                        };
                        for (arg_name, arg_val) in arg_pairs {
                            out.push_str("<parameter=");
                            out.push_str(&arg_name);
                            out.push_str(">\n");
                            match arg_val {
                                Value::String(s) => out.push_str(&s),
                                other => out.push_str(&other.to_string()),
                            }
                            out.push_str("\n</parameter>\n");
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&content_raw);
                out.push_str("\n<|im_end|>\n");
            }
            _ => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&content_raw);
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if !opts.enable_thinking || opts.reasoning_effort == "off" {
            out.push_str("</think>");
        }
    }
    out
}

/// Format only the single-message fork delta for Qwen 4 (without duplicating the leading system header).
pub fn format_qwen4_fork_delta(
    messages: &[Value],
    opts: &QwenPromptOptions,
    add_generation_prompt: bool,
) -> String {
    format_qwen4_tail_messages(messages, opts, add_generation_prompt)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Clone, Debug, Default)]
pub struct ParsedFullOutput {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub truncated_tool_call: bool,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ToolSchemaIndex {
    // tool_name -> param_name -> JSON Schema type ("string", "integer", "number", "boolean", "object", "array")
    param_types: HashMap<String, HashMap<String, String>>,
}

impl ToolSchemaIndex {
    pub(crate) fn from_tools(tools: &[Value]) -> Self {
        let mut param_types = HashMap::new();
        for t in tools {
            let func = t.get("function").unwrap_or(t);
            let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let mut props_map = HashMap::new();
            if let Some(props) = func
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|p| p.as_object())
            {
                for (pk, pv) in props {
                    if let Some(ty) = pv.get("type").and_then(|v| v.as_str()) {
                        props_map.insert(pk.clone(), ty.to_owned());
                    } else if let Some(arr) = pv.get("type").and_then(|v| v.as_array()) {
                        if let Some(first_non_null) = arr
                            .iter()
                            .filter_map(|v| v.as_str())
                            .find(|&s| s != "null")
                        {
                            props_map.insert(pk.clone(), first_non_null.to_owned());
                        }
                    }
                }
            }
            param_types.insert(name.to_owned(), props_map);
        }
        Self { param_types }
    }

    pub(crate) fn normalize_tool_name(&self, raw_name: &str) -> String {
        let trimmed = raw_name.trim();
        if !self.param_types.contains_key(trimmed) {
            for prefix in ["tools.", "functions.", "default_api."] {
                if let Some(stripped) = trimmed.strip_prefix(prefix)
                    && self.param_types.contains_key(stripped)
                {
                    return stripped.to_owned();
                }
            }
        }
        trimmed.to_owned()
    }

    pub(crate) fn coerce(&self, tool_name: &str, param_name: &str, raw_val: &str) -> Value {
        let expected = self
            .param_types
            .get(tool_name)
            .and_then(|m| m.get(param_name))
            .map(|s| s.as_str());

        match expected {
            Some("string") => Value::String(raw_val.to_owned()),
            Some("boolean") => match raw_val.trim() {
                "true" | "True" => Value::Bool(true),
                "false" | "False" => Value::Bool(false),
                _ => Value::String(raw_val.to_owned()),
            },
            Some("integer") => {
                if let Ok(n) = raw_val.trim().parse::<i64>() {
                    Value::Number(n.into())
                } else if let Ok(n) = raw_val.trim().parse::<u64>() {
                    Value::Number(n.into())
                } else {
                    Value::String(raw_val.to_owned())
                }
            }
            Some("number") => serde_json::from_str::<serde_json::Number>(raw_val.trim())
                .map(Value::Number)
                .unwrap_or_else(|_| Value::String(raw_val.to_owned())),
            Some("object") | Some("array") => try_parse_or_repair_json(raw_val.trim())
                .unwrap_or_else(|| Value::String(raw_val.to_owned())),
            _ => {
                let trimmed = raw_val.trim();
                if matches!(trimmed, "true" | "false" | "null")
                    || (trimmed.starts_with('{') && trimmed.ends_with('}'))
                    || (trimmed.starts_with('[') && trimmed.ends_with(']'))
                {
                    try_parse_or_repair_json(trimmed)
                        .unwrap_or_else(|| Value::String(raw_val.to_owned()))
                } else {
                    Value::String(raw_val.to_owned())
                }
            }
        }
    }
}

fn is_valid_json_after_comma(s: &str, in_object: bool) -> bool {
    let trimmed = s.trim_start();
    let Some(first) = trimmed.as_bytes().first().copied() else {
        return false;
    };
    if in_object {
        if first != b'"' {
            return false;
        }
        // In a JSON object, `,` after a value must start a quoted key followed by `:`!
        let rest = &trimmed[1..];
        let mut esc = false;
        for (i, b) in rest.bytes().enumerate() {
            if esc {
                esc = false;
                continue;
            }
            if b == b'\\' {
                esc = true;
                continue;
            }
            if b == b'"' {
                return rest[i + 1..].trim_start().starts_with(':');
            }
            if b == b'\n' || b == b'\r' {
                return false;
            }
        }
        false
    } else {
        matches!(first, b'"' | b'{' | b'[' | b'-' | b'0'..=b'9')
            || trimmed.starts_with("true")
            || trimmed.starts_with("false")
            || trimmed.starts_with("null")
    }
}

fn is_valid_json_after_closer(s: &str) -> bool {
    let trimmed = s.trim_start();
    trimmed.is_empty()
        || matches!(
            trimmed.as_bytes()[0],
            b',' | b'}' | b']'
        )
}

/// Parse strict JSON first; on failure for `{...}` or `[...]`, repair unescaped inner double-quotes
/// and raw control newlines inside string literals (the #1 DSML `edit` failure mode on Rust/TS code)
/// and re-parse with `serde_json`, accepting the repair only if it yields valid JSON.
pub(crate) fn try_parse_or_repair_json(trimmed: &str) -> Option<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Some(v);
    }
    if !(trimmed.starts_with('{') || trimmed.starts_with('[')) {
        return None;
    }

    let mut out = String::with_capacity(trimmed.len() + 32);
    let mut stack: Vec<u8> = Vec::new();
    let mut in_string = false;
    let mut esc = false;
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let ch = trimmed[i..].chars().next()?;
        let ch_len = ch.len_utf8();
        if !in_string {
            match ch {
                '"' => {
                    in_string = true;
                    out.push('"');
                }
                '{' | '[' => {
                    stack.push(ch as u8);
                    out.push(ch);
                }
                '}' | ']' => {
                    let _ = stack.pop();
                    out.push(ch);
                }
                _ => out.push(ch),
            }
            i += ch_len;
            continue;
        }

        if esc {
            esc = false;
            out.push(ch);
            i += ch_len;
            continue;
        }
        match ch {
            '\\' => {
                esc = true;
                out.push('\\');
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '"' => {
                let rest = &trimmed[i + 1..];
                let after_ws = rest.trim_start();
                let in_obj = stack.last().copied() == Some(b'{');
                let is_closing = match after_ws.as_bytes().first().copied() {
                    None => true,
                    Some(b':') => in_obj,
                    Some(b',') => is_valid_json_after_comma(&after_ws[1..], in_obj),
                    Some(b'}') => in_obj && is_valid_json_after_closer(&after_ws[1..]),
                    Some(b']') => !in_obj && is_valid_json_after_closer(&after_ws[1..]),
                    _ => false,
                };
                if is_closing {
                    in_string = false;
                    out.push('"');
                } else {
                    out.push_str("\\\"");
                }
            }
            _ => out.push(ch),
        }
        i += ch_len;
    }

    serde_json::from_str::<Value>(&out).ok()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParserState {
    InThink,
    AfterThinkSkipNl(u8),
    Content,
    InToolCall,
}

/// Incremental streaming parser for `Qwen3.8-Flash-Next` outputs:
/// - splits `<think>...</think>` into OpenAI `reasoning_content` vs `content`
/// - parses `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
///   (plus JSON `<tool_call>{"name":...}</tool_call>` fallback) into typed OpenAI `tool_calls`.
pub struct QwenStreamParser {
    state: ParserState,
    tools_enabled: bool,
    schema: ToolSchemaIndex,
    id_seed: u64,
    tool_call_count: usize,
    had_truncated_tool_call: bool,
    buf: String,
    last_think_byte: Option<u8>,
    emitted_content_any: bool,
}

fn holdback_prefix_len(s: &str, patterns: &[&str]) -> usize {
    let mut keep = 0usize;
    for pat in patterns {
        let max_check = s.len().min(pat.len().saturating_sub(1));
        for len in (1..=max_check).rev() {
            if len <= keep {
                break;
            }
            let start = s.len() - len;
            if s.is_char_boundary(start) && pat.starts_with(&s[start..]) {
                keep = len;
                break;
            }
        }
    }
    keep
}

fn strip_single_bookend_newlines(s: &str) -> &str {
    let s = s.strip_prefix('\n').unwrap_or(s);
    s.strip_suffix('\n').unwrap_or(s)
}

#[inline]
pub(crate) fn is_think_quote_byte(b: u8) -> bool {
    matches!(b, b'`' | b'"' | b'\'')
}

/// Finds the first `</think>` not immediately wrapped in matching quotes
/// (`` `</think>` ``, `"</think>"`, or `'</think>'`).
pub(crate) fn find_unquoted_end_think(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    const TAG: &str = "</think>";
    let mut off = 0usize;
    while let Some(rel) = s[off..].find(TAG) {
        let idx = off + rel;
        let after = idx + TAG.len();
        let quoted = idx > 0
            && after < bytes.len()
            && is_think_quote_byte(bytes[idx - 1])
            && bytes[after] == bytes[idx - 1];
        if !quoted {
            return Some(idx);
        }
        off = after + 1;
    }
    None
}

impl QwenStreamParser {
    pub fn new(prompt_opens_think: bool, tools: &[Value], id_seed: u64) -> Self {
        Self {
            state: if prompt_opens_think {
                ParserState::InThink
            } else {
                ParserState::Content
            },
            tools_enabled: !tools.is_empty(),
            schema: ToolSchemaIndex::from_tools(tools),
            id_seed,
            tool_call_count: 0,
            had_truncated_tool_call: false,
            buf: String::new(),
            last_think_byte: None,
            emitted_content_any: false,
        }
    }

    pub fn tool_call_count(&self) -> usize {
        self.tool_call_count
    }

    pub fn had_truncated_tool_call(&self) -> bool {
        self.had_truncated_tool_call
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ParsedDelta> {
        if chunk.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(chunk);
        let mut out = Vec::new();
        self.drain_ready(false, &mut out);
        out
    }

    pub fn finish(&mut self) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        self.drain_ready(true, &mut out);
        if self.buf.is_empty() {
            return out;
        }
        let rem = std::mem::take(&mut self.buf);
        match self.state {
            ParserState::InThink => {
                if !rem.is_empty() {
                    out.push(ParsedDelta::Reasoning(rem));
                }
            }
            ParserState::AfterThinkSkipNl(_) | ParserState::Content => {
                if !rem.is_empty() {
                    // Don't emit pure whitespace after tool calls
                    if self.tool_call_count == 0 || !rem.trim().is_empty() {
                        self.emitted_content_any = true;
                        out.push(ParsedDelta::Content(rem));
                    }
                }
            }
            ParserState::InToolCall => {
                if !rem.trim().is_empty() {
                    self.had_truncated_tool_call = true;
                }
            }
        }
        out
    }

    pub fn parse_full(
        full_text: &str,
        prompt_opens_think: bool,
        tools: &[Value],
        id_seed: u64,
    ) -> ParsedFullOutput {
        let mut parser = Self::new(prompt_opens_think, tools, id_seed);
        let mut deltas = parser.push(full_text);
        deltas.extend(parser.finish());
        let mut res = ParsedFullOutput::default();
        for d in deltas {
            match d {
                ParsedDelta::Reasoning(s) => res.reasoning.push_str(&s),
                ParsedDelta::Content(s) => res.content.push_str(&s),
                ParsedDelta::ToolCall(tc) => res.tool_calls.push(tc),
            }
        }
        res.truncated_tool_call = parser.had_truncated_tool_call();
        res
    }

    fn drain_ready(&mut self, eof: bool, out: &mut Vec<ParsedDelta>) {
        loop {
            match self.state {
                ParserState::InThink => {
                    if let Some(pos) = self.buf.find("</think>") {
                        let after = pos + "</think>".len();
                        let prev_b = if pos > 0 {
                            Some(self.buf.as_bytes()[pos - 1])
                        } else {
                            self.last_think_byte
                        };
                        if let Some(q) = prev_b.filter(|&b| is_think_quote_byte(b)) {
                            if after == self.buf.len() && !eof {
                                break;
                            }
                            if after < self.buf.len() && self.buf.as_bytes()[after] == q {
                                let r: String = self.buf.drain(..after + 1).collect();
                                self.last_think_byte = Some(q);
                                out.push(ParsedDelta::Reasoning(r));
                                continue;
                            }
                        }
                        let mut reasoning_part = &self.buf[..pos];
                        if let Some(stripped) = reasoning_part.strip_suffix('\n') {
                            reasoning_part = stripped;
                        }
                        if !reasoning_part.is_empty() {
                            out.push(ParsedDelta::Reasoning(reasoning_part.to_owned()));
                        }
                        self.buf.drain(..after);
                        self.state = ParserState::AfterThinkSkipNl(2);
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        holdback_prefix_len(&self.buf, &["\n</think>", "</think>"])
                    };
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 && self.buf.is_char_boundary(emit_len) {
                        let s: String = self.buf.drain(..emit_len).collect();
                        if !s.is_empty() {
                            if let Some(&b) = s.as_bytes().last() {
                                self.last_think_byte = Some(b);
                            }
                            out.push(ParsedDelta::Reasoning(s));
                        }
                    }
                    break;
                }
                ParserState::AfterThinkSkipNl(mut rem_nl) => {
                    let mut consumed = 0usize;
                    for b in self.buf.bytes() {
                        if rem_nl > 0 && b == b'\n' {
                            consumed += 1;
                            rem_nl -= 1;
                        } else {
                            rem_nl = 0;
                            break;
                        }
                    }
                    if consumed > 0 {
                        self.buf.drain(..consumed);
                    }
                    if rem_nl == 0 || !self.buf.is_empty() {
                        self.state = ParserState::Content;
                        continue;
                    }
                    self.state = ParserState::AfterThinkSkipNl(rem_nl);
                    break;
                }
                ParserState::Content => {
                    if !self.tools_enabled {
                        if !self.buf.is_empty() {
                            let s = std::mem::take(&mut self.buf);
                            self.emitted_content_any = true;
                            out.push(ParsedDelta::Content(s));
                        }
                        break;
                    }

                    if let Some(pos) = self.buf.find("<tool_call>") {
                        let before = &self.buf[..pos];
                        let trimmed_before = if self.tool_call_count > 0 && before.trim().is_empty() {
                            ""
                        } else if !self.emitted_content_any && before.trim().is_empty() {
                            ""
                        } else {
                            before.trim_end_matches('\n')
                        };
                        if !trimmed_before.is_empty() {
                            self.emitted_content_any = true;
                            out.push(ParsedDelta::Content(trimmed_before.to_owned()));
                        }
                        self.buf.drain(..pos + "<tool_call>".len());
                        self.state = ParserState::InToolCall;
                        continue;
                    }

                    // If we already emitted tool calls and only whitespace is buffered, hold it in case another <tool_call> follows.
                    if self.tool_call_count > 0 && self.buf.trim().is_empty() {
                        break;
                    }

                    let keep = holdback_prefix_len(
                        &self.buf,
                        &["\n\n<tool_call>", "\n<tool_call>", "<tool_call>"],
                    );
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 && self.buf.is_char_boundary(emit_len) {
                        let s: String = self.buf.drain(..emit_len).collect();
                        if !s.is_empty() {
                            self.emitted_content_any = true;
                            out.push(ParsedDelta::Content(s));
                        }
                    }
                    break;
                }
                ParserState::InToolCall => {
                    if let Some(pos) = self.buf.find("</tool_call>") {
                        let body: String = self.buf.drain(..pos).collect();
                        self.buf.drain(.."</tool_call>".len());
                        if let Some(tc) = self.parse_tool_call_body(&body) {
                            out.push(ParsedDelta::ToolCall(tc));
                        } else if !body.trim().is_empty() {
                            self.emitted_content_any = true;
                            out.push(ParsedDelta::Content(format!("<tool_call>{body}</tool_call>")));
                        }
                        self.state = ParserState::Content;
                        continue;
                    }
                    break;
                }
            }
        }
    }

    fn parse_tool_call_body(&mut self, raw: &str) -> Option<ParsedToolCall> {
        let trimmed = raw.trim();

        // 1. Primary Qwen3.8 XML format: <function=NAME> ... <parameter=KEY>VAL</parameter> ... </function>
        if let Some(fn_start) = trimmed.find("<function=") {
            let after_fn = &trimmed[fn_start + "<function=".len()..];
            let name_end = after_fn.find('>')?;
            let raw_name = after_fn[..name_end].trim();
            if raw_name.is_empty() {
                return None;
            }
            let name = self.schema.normalize_tool_name(raw_name);
            let body_after_name = &after_fn[name_end + 1..];
            let params_region = match body_after_name.rfind("</function>") {
                Some(end_idx) => &body_after_name[..end_idx],
                None => body_after_name,
            };

            let mut pairs: Vec<(String, Value)> = Vec::new();
            let mut cursor = params_region;
            while let Some(p_start) = cursor.find("<parameter=") {
                let after_p = &cursor[p_start + "<parameter=".len()..];
                let Some(p_name_end) = after_p.find('>') else {
                    break;
                };
                let p_name = after_p[..p_name_end].trim().to_owned();
                let val_start = &after_p[p_name_end + 1..];
                let (raw_val, rest) = match val_start.find("</parameter>") {
                    Some(v_end) => (&val_start[..v_end], &val_start[v_end + "</parameter>".len()..]),
                    None => (val_start, ""),
                };
                let val_clean = strip_single_bookend_newlines(raw_val);
                let coerced = self.schema.coerce(&name, &p_name, val_clean);
                pairs.push((p_name, coerced));
                cursor = rest;
            }

            let arguments = serialize_ordered_json_object(&pairs);
            let index = self.tool_call_count;
            self.tool_call_count += 1;
            return Some(ParsedToolCall {
                index,
                id: format!("call_{}_{}", self.id_seed, index),
                name,
                arguments,
            });
        }

        // 2. Fallback JSON format: {"name": "...", "arguments": {...}}
        if trimmed.starts_with('{')
            && let Ok(v) = serde_json::from_str::<Value>(trimmed)
            && let Some(raw_name) = v.get("name").and_then(|n| n.as_str())
        {
            let name = self.schema.normalize_tool_name(raw_name);
            let arguments = match v.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_owned(),
            };
            let index = self.tool_call_count;
            self.tool_call_count += 1;
            return Some(ParsedToolCall {
                index,
                id: format!("call_{}_{}", self.id_seed, index),
                name,
                arguments,
            });
        }

        None
    }
}

pub fn tool_call_to_openai_json(tc: &ParsedToolCall) -> Value {
    json!({
        "index": tc.index,
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": tc.arguments,
        }
    })
}

#[inline]
fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn fnv1a_json_canonical(mut h: u64, val: &Value) -> u64 {
    match val {
        Value::Null => fnv1a_update(h, b"null"),
        Value::Bool(true) => fnv1a_update(h, b"true"),
        Value::Bool(false) => fnv1a_update(h, b"false"),
        Value::Number(n) => fnv1a_update(h, n.to_string().as_bytes()),
        Value::String(s) => {
            h = fnv1a_update(h, b"s:");
            h = fnv1a_update(h, &(s.len() as u64).to_le_bytes());
            fnv1a_update(h, s.as_bytes())
        }
        Value::Array(arr) => {
            h = fnv1a_update(h, b"[");
            for item in arr {
                h = fnv1a_json_canonical(h, item);
                h = fnv1a_update(h, b",");
            }
            fnv1a_update(h, b"]")
        }
        Value::Object(map) => {
            h = fnv1a_update(h, b"{");
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_unstable();
            for k in keys {
                h = fnv1a_update(h, k.as_bytes());
                h = fnv1a_update(h, b":");
                h = fnv1a_json_canonical(h, &map[k]);
                h = fnv1a_update(h, b";");
            }
            fnv1a_update(h, b"}")
        }
    }
}

pub fn canonical_tools_digest(tools: &[Value]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for t in tools {
        h = fnv1a_json_canonical(h, t);
        h = fnv1a_update(h, b"|");
    }
    h
}

/// Canonical semantic digest of a single OpenAI chat message.
/// Ignores `reasoning_content` / `reasoning` whitespace/cutoff/omission on `assistant` messages
/// and normalizes tool-call JSON arguments so historical `<think>` normalization in Pi
/// never invalidates the live GPU KV+GDN prefix cache.
pub fn canonical_message_digest(msg: &Value) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let raw_role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
    let role = if raw_role == "developer" {
        "system"
    } else {
        raw_role
    };
    h = fnv1a_update(h, role.as_bytes());
    h = fnv1a_update(h, &[0]);

    let content_raw = render_message_text(msg.get("content").unwrap_or(&Value::Null));
    let content = content_raw.trim();
    h = fnv1a_update(h, &(content.len() as u64).to_le_bytes());
    h = fnv1a_update(h, content.as_bytes());
    h = fnv1a_update(h, &[0]);
    if let Some(arr) = msg.get("content").and_then(|v| v.as_array()) {
        for item in arr {
            if item.get("type").and_then(|v| v.as_str()) == Some("airig_vision_span")
                && let Some(sha) = item.get("sha256").and_then(|v| v.as_str())
            {
                h = fnv1a_update(h, b"mm:");
                h = fnv1a_update(h, sha.as_bytes());
                h = fnv1a_update(h, &[0]);
            }
        }
    }

    if role == "assistant"
        && let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array())
    {
        for tc in tcs {
            let func = tc.get("function").unwrap_or(tc);
            let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            h = fnv1a_update(h, b"tc:");
            h = fnv1a_update(h, name.as_bytes());
            h = fnv1a_update(h, b"=");
            match func.get("arguments") {
                Some(Value::String(s)) => {
                    if let Ok(parsed) = serde_json::from_str::<Value>(s.trim()) {
                        h = fnv1a_json_canonical(h, &parsed);
                    } else {
                        h = fnv1a_update(h, s.trim().as_bytes());
                    }
                }
                Some(other) => {
                    h = fnv1a_json_canonical(h, other);
                }
                None => {
                    h = fnv1a_json_canonical(h, &json!({}));
                }
            }
            h = fnv1a_update(h, &[0]);
        }
    }
    h
}

/// Matching canonical semantic digest computed directly from AI-Rig's parsed assistant output
/// at the end of a turn, guaranteed to equal `canonical_message_digest` when replayed by Pi.
pub fn canonical_assistant_output_digest(parsed: &ParsedFullOutput) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a_update(h, b"assistant");
    h = fnv1a_update(h, &[0]);
    let content = parsed.content.trim();
    h = fnv1a_update(h, &(content.len() as u64).to_le_bytes());
    h = fnv1a_update(h, content.as_bytes());
    h = fnv1a_update(h, &[0]);
    for tc in &parsed.tool_calls {
        h = fnv1a_update(h, b"tc:");
        h = fnv1a_update(h, tc.name.as_bytes());
        h = fnv1a_update(h, b"=");
        if let Ok(val) = serde_json::from_str::<Value>(tc.arguments.trim()) {
            h = fnv1a_json_canonical(h, &val);
        } else {
            h = fnv1a_update(h, tc.arguments.trim().as_bytes());
        }
        h = fnv1a_update(h, &[0]);
    }
    h
}

#[inline]
fn has_min_distinct_tokens(slice: &[u32], min_distinct: usize) -> bool {
    let mut seen = [0u32; 16];
    let target = min_distinct.clamp(1, seen.len());
    let mut cnt = 0usize;
    for &t in slice {
        if !seen[..cnt].contains(&t) {
            seen[cnt] = t;
            cnt += 1;
            if cnt >= target {
                return true;
            }
        }
    }
    false
}

/// Online `<think>` reasoning loop detector (`< 2 us` per decode step):
/// - Triggers on 2x consecutive exact block repetition for `L in 24..=256` (>= 48 tokens),
///   3x consecutive exact block repetition for `L in 8..24`, or 4x non-overlapping occurrence
///   of the trailing 28-token shingle (`>= 12` distinct tokens) within the last 2,048 `<think>` tokens.
/// - Guards against repeated Rust/code builder chains (e.g. `.ok().map(|s| s.trim())`) and repeated
///   file paths via the 28-token / 12-distinct / 4x non-adjacent bar, and guards against 1-3 token
///   formatting runs (whitespace / Markdown dividers) via `>= 4` distinct tokens on consecutive checks.
pub fn detect_thinking_loop(think_tokens: &[u32]) -> bool {
    let n = think_tokens.len();
    if n < 24 {
        return false;
    }
    let max_l2 = (n / 2).min(256);
    for l in 24..=max_l2 {
        let tail = &think_tokens[n - l..n];
        if think_tokens[n - 2 * l..n - l] == *tail && has_min_distinct_tokens(tail, 4) {
            return true;
        }
    }
    let max_l3 = (n / 3).min(23);
    for l in 8..=max_l3 {
        let tail = &think_tokens[n - l..n];
        if think_tokens[n - 2 * l..n - l] == *tail
            && think_tokens[n - 3 * l..n - 2 * l] == *tail
            && has_min_distinct_tokens(tail, 4)
        {
            return true;
        }
    }
    let max_l4 = (n / 4).min(7);
    for l in 4..=max_l4 {
        let tail = &think_tokens[n - l..n];
        if think_tokens[n - 2 * l..n - l] == *tail
            && think_tokens[n - 3 * l..n - 2 * l] == *tail
            && think_tokens[n - 4 * l..n - 3 * l] == *tail
            && has_min_distinct_tokens(tail, 4)
        {
            return true;
        }
    }
    if n >= 140 {
        const SHINGLE: usize = 28;
        let shingle = &think_tokens[n - SHINGLE..n];
        if has_min_distinct_tokens(shingle, 12) {
            let scan_start = n.saturating_sub(2048);
            let end_limit = n - 2 * SHINGLE;
            let mut hits = 0usize;
            let mut pos = scan_start;
            while pos <= end_limit {
                if &think_tokens[pos..pos + SHINGLE] == shingle {
                    hits += 1;
                    // `hits >= 3` non-overlapping prior matches + current tail = 4th total occurrence
                    // (catches genuine `ABACADA` reasoning oscillations without false-positiving on
                    // repeated 12-20 token code idioms or file paths inside `<think>`).
                    if hits >= 3 {
                        return true;
                    }
                    pos += SHINGLE;
                } else {
                    pos += 1;
                }
            }
        }
    }
    false
}

/// Online post-`</think>` visible content loop detector:
/// Returns `Some(duplicate_tail_tokens)` on:
/// - 4x consecutive block repeat (`L in 6..20`, `>= 4` distinct tokens),
/// - 3x consecutive block repeat (`L in 20..=160`, `>= 4` distinct tokens), or
/// - 4x non-overlapping occurrence of a 32-token trailing prose shingle (`>= 14` distinct tokens,
///   containing none of `tool_marker_tokens`) within the last 2,048 post-think tokens.
pub fn detect_content_loop(post_think_tokens: &[u32]) -> Option<usize> {
    detect_content_loop_with_exempt(post_think_tokens, &[])
}

#[inline]
fn has_min_distinct_non_ws_bytes(seg: &[u8], min_distinct: usize) -> bool {
    let mut seen = [0u8; 16];
    let target = min_distinct.clamp(1, seen.len());
    let mut cnt = 0usize;
    for &b in seg {
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
            continue;
        }
        if !seen[..cnt].contains(&b) {
            seen[cnt] = b;
            cnt += 1;
            if cnt >= target {
                return true;
            }
        }
    }
    false
}

fn trim_fuzzy_trailing_sentence_loop(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut spans: Vec<(usize, usize, String)> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let is_term = if bytes[i] == b'\n' {
            true
        } else if matches!(bytes[i], b'.' | b'!' | b'?') {
            while i + 1 < bytes.len() && matches!(bytes[i + 1], b'.' | b'!' | b'?') {
                i += 1;
            }
            i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace()
        } else {
            false
        };
        if is_term || i + 1 == bytes.len() {
            let end = i + 1;
            let seg = &text[start..end];
            let norm = normalize_reasoning_digits_and_ws(seg);
            let anchor = if norm.len() >= 36 {
                let mut cut = 38.min(norm.len());
                while cut > 0 && !norm.is_char_boundary(cut) {
                    cut -= 1;
                }
                norm[..cut].to_owned()
            } else {
                String::new()
            };
            spans.push((start, end, anchor));
            start = end;
        }
        i += 1;
    }
    if spans.len() < 4 {
        return None;
    }
    let tail_start = spans.len().saturating_sub(14);
    let mut counts: Vec<(&str, usize, usize)> = Vec::new();
    for &(_, end, ref anchor) in &spans[tail_start..] {
        if anchor.is_empty() {
            continue;
        }
        if let Some(entry) = counts.iter_mut().find(|(a, _, _)| *a == anchor.as_str()) {
            entry.1 += 1;
        } else {
            counts.push((anchor.as_str(), 1, end));
        }
    }
    let mut earliest = text.len();
    for &(_, cnt, first_end) in &counts {
        if cnt >= 3 && first_end > 0 && first_end < earliest {
            earliest = first_end;
        }
    }
    if earliest < text.len() {
        let trimmed_end = text[..earliest].trim_end().len();
        (trimmed_end > 0 && trimmed_end < text.len()).then_some(trimmed_end)
    } else {
        None
    }
}

fn normalize_reasoning_digits_and_ws(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_ws = true;
    let mut prev_digit = false;
    for ch in raw.chars() {
        if ch.is_ascii_digit() {
            if !prev_digit {
                out.push('#');
                prev_digit = true;
            }
            prev_ws = false;
        } else if ch.is_ascii_whitespace() {
            prev_digit = false;
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            prev_digit = false;
            prev_ws = false;
            out.push(ch.to_ascii_lowercase());
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn fnv1a_bytes_local(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Computes digit-invariant + sentence-aligned FNV-1a signatures (`1..=4` hashes) over a
/// normalized `<think>` block (with loop-reaction preambles and ASCII digit mutations collapsed)
/// so cross-turn duplicate `<think>` monologues are detected even when digits or openers shift.
pub fn normalized_reasoning_signatures(raw: &str) -> Vec<u64> {
    let norm = normalize_reasoning_digits_and_ws(raw);
    let mut rest = norm.as_str();
    loop {
        let before = rest;
        for prefix in [
            "i keep hitting loop guard.",
            "i keep hitting loop guard",
            "let me stop probing.",
            "let me stop probing",
            "i need to stop probing and start editing.",
            "i need to stop probing.",
            "i need to stop probing",
            "good.",
            "now let me ",
            "let me ",
            "i need to ",
        ] {
            if let Some(stripped) = rest.strip_prefix(prefix) {
                rest = stripped.trim_start();
            }
        }
        if rest.len() == before.len() {
            break;
        }
    }
    if rest.len() < 120 {
        return Vec::new();
    }
    let mut head_end = 140.min(rest.len());
    while head_end > 0 && !rest.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut sigs = Vec::with_capacity(4);
    sigs.push(fnv1a_bytes_local(&rest.as_bytes()[..head_end]));
    for sent in rest.split(". ") {
        let s = sent.trim();
        if s.len() >= 64 {
            let mut cut = 110.min(s.len());
            while cut > 0 && !s.is_char_boundary(cut) {
                cut -= 1;
            }
            let h = fnv1a_bytes_local(&s.as_bytes()[..cut]);
            if !sigs.contains(&h) {
                sigs.push(h);
                if sigs.len() >= 4 {
                    break;
                }
            }
        }
    }
    sigs
}

/// Condenses a duplicated cross-turn `<think>` block down to a single clean opening sentence
/// (stripping loop-guard reaction preambles) instead of `""` so DeepSeek-V4.1 never sees empty
/// `<think></think>` turns that induce `0`-token thinking short-circuits on subsequent steps.
pub fn condense_duplicate_reasoning(raw: &str) -> String {
    let mut rest = raw.trim();
    loop {
        let before = rest;
        for prefix in [
            "I keep hitting loop guard.",
            "I keep getting blocked.",
            "Let me stop probing and start editing.",
            "Let me stop probing.",
            "I need to stop probing and start editing.",
            "I need to stop probing.",
            "Good.",
        ] {
            if let Some(s) = rest.strip_prefix(prefix) {
                rest = s.trim_start();
            }
        }
        if rest.len() == before.len() {
            break;
        }
    }
    let first_line = rest.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim();
    let sentence = if let Some(dot) = first_line.find(". ") {
        &first_line[..=dot]
    } else {
        first_line
    };
    if sentence.is_empty() {
        return "Proceeding to the next concrete action.".to_owned();
    }
    if sentence.len() <= 160 {
        if sentence.ends_with(['.', '!', '?']) {
            sentence.to_owned()
        } else {
            format!("{sentence}.")
        }
    } else {
        let mut cut = 156.min(sentence.len());
        while cut > 0 && !sentence.is_char_boundary(cut) {
            cut -= 1;
        }
        let clipped = sentence[..cut].trim_end_matches(|c: char| !c.is_alphanumeric());
        format!("{clipped}.")
    }
}

/// Trims degenerated cyclic repetition tails (e.g. `"Let me read. Let me do that. Let me read. Let"`,
/// repeated multi-sentence paragraphs chopped mid-token by `detect_thinking_loop`, or 3+ fuzzy
/// clause loops) from a `<think>` reasoning block, leaving a single complete copy ending on a
/// valid UTF-8 boundary and sentence terminator.
/// Returns `(cleaned, did_change)`; healthy reasoning blocks return `(raw.to_owned(), false)`.
pub fn sanitize_reasoning_text(raw: &str) -> (String, bool) {
    let trimmed = raw.trim_end();
    if trimmed.len() < 40 {
        return (raw.to_owned(), false);
    }
    let mut end = trimmed.len();
    let bytes = trimmed.as_bytes();
    let mut changed = false;

    for _ in 0..3 {
        let n = end;
        if n < 40 {
            break;
        }
        let mut found_p: Option<usize> = None;
        let max_p4 = (n / 4).min(24);
        for p in 10..=max_p4 {
            let seg = &bytes[n - p..n];
            if bytes[n - 2 * p..n - p] == *seg
                && bytes[n - 3 * p..n - 2 * p] == *seg
                && bytes[n - 4 * p..n - 3 * p] == *seg
                && has_min_distinct_non_ws_bytes(seg, 4)
            {
                found_p = Some(p);
                break;
            }
        }
        if found_p.is_none() {
            let max_p3 = (n / 3).min(120);
            for p in 24..=max_p3 {
                let seg = &bytes[n - p..n];
                if bytes[n - 2 * p..n - p] == *seg
                    && bytes[n - 3 * p..n - 2 * p] == *seg
                    && has_min_distinct_non_ws_bytes(seg, 5)
                {
                    found_p = Some(p);
                    break;
                }
            }
        }
        if found_p.is_none() {
            let max_p2 = (n / 2).min(2400);
            for p in 72..=max_p2 {
                let seg = &bytes[n - p..n];
                if bytes[n - 2 * p..n - p] == *seg
                    && (seg.windows(2).any(|w| w == b". " || w == b".\n"))
                    && has_min_distinct_non_ws_bytes(seg, 8)
                {
                    found_p = Some(p);
                    break;
                }
            }
        }
        let Some(p) = found_p else {
            break;
        };
        let mut p1 = n - p;
        let mut p2 = n;
        while p1 > 0 && bytes[p1 - 1] == bytes[p2 - 1] {
            p1 -= 1;
            p2 -= 1;
        }
        let mut keep = p1 + p;
        if keep < n
            && matches!(bytes[keep], b'.' | b'!' | b'?')
            && (keep == 0 || !matches!(bytes[keep - 1], b'.' | b'!' | b'?'))
        {
            keep += 1;
        }
        while keep < n && !trimmed.is_char_boundary(keep) {
            keep += 1;
        }
        while keep > 0 && bytes[keep - 1].is_ascii_whitespace() {
            keep -= 1;
        }
        if keep >= n {
            break;
        }
        end = keep;
        changed = true;
    }

    if let Some(fuzzy_cut) = trim_fuzzy_trailing_sentence_loop(&trimmed[..end]) {
        end = fuzzy_cut;
        changed = true;
    }

    if changed {
        (trimmed[..end].to_owned(), true)
    } else {
        (raw.to_owned(), false)
    }
}

pub fn detect_content_loop_with_exempt(
    post_think_tokens: &[u32],
    tool_marker_tokens: &[u32],
) -> Option<usize> {
    let n = post_think_tokens.len();
    if n < 24 {
        return None;
    }
    let max_l4 = (n / 4).min(19);
    for l in 6..=max_l4 {
        let tail = &post_think_tokens[n - l..n];
        if post_think_tokens[n - 2 * l..n - l] == *tail
            && post_think_tokens[n - 3 * l..n - 2 * l] == *tail
            && post_think_tokens[n - 4 * l..n - 3 * l] == *tail
            && has_min_distinct_tokens(tail, 4)
        {
            return Some(3 * l);
        }
    }
    let max_l3 = (n / 3).min(160);
    for l in 20..=max_l3 {
        let tail = &post_think_tokens[n - l..n];
        if post_think_tokens[n - 2 * l..n - l] == *tail
            && post_think_tokens[n - 3 * l..n - 2 * l] == *tail
            && has_min_distinct_tokens(tail, 4)
        {
            return Some(2 * l);
        }
    }
    if n >= 160 {
        const SHINGLE: usize = 32;
        // Never apply non-adjacent prose paragraph shingle matching once post-think tokens
        // have entered a tool-call block (`｜DSML｜`, `<tool_call>`, `<function=`, `invoke`):
        // `edit` (`oldText` + `newText`) and `write` legitimately repeat 32+ token boilerplate
        // code blocks 4-8 times non-adjacently, whereas consecutive loops are caught above.
        let in_tool_call_block = !tool_marker_tokens.is_empty()
            && post_think_tokens
                .iter()
                .any(|t| tool_marker_tokens.contains(t));
        let shingle = &post_think_tokens[n - SHINGLE..n];
        if !in_tool_call_block && has_min_distinct_tokens(shingle, 14) {
            let scan_start = n.saturating_sub(2048);
            let end_limit = n - 2 * SHINGLE;
            let mut hits = 0usize;
            let mut pos = scan_start;
            while pos <= end_limit {
                if &post_think_tokens[pos..pos + SHINGLE] == shingle {
                    hits += 1;
                    if hits >= 3 {
                        return Some(SHINGLE);
                    }
                    pos += SHINGLE;
                } else {
                    pos += 1;
                }
            }
        }
    }
    None
}
