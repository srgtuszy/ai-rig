use crate::qwen_chat::{
    ParsedDelta, ParsedFullOutput, ParsedToolCall, ToolSchemaIndex, find_unquoted_end_think,
    is_think_quote_byte, parse_ordered_json_object_str, render_message_text,
    serialize_ordered_json_object, try_parse_or_repair_json,
};
use serde_json::Value;
use std::collections::HashMap;

pub const DSV41_BOS: &str = "<｜begin▁of▁sentence｜>";
pub const DSV41_EOS: &str = "<｜end▁of▁sentence｜>";
pub const DSV41_SYS: &str = "<｜System｜>";
pub const DSV41_USER: &str = "<｜User｜>";
pub const DSV41_ASST: &str = "<｜Assistant｜>";
pub const DSV41_REMINDER: &str = "<｜latest_reminder｜>";
pub const DSV41_IMG: &str = "<｜deepseek_image｜>";
pub const DSV41_DSML: &str = "｜DSML｜";

const DSML_CALLS_OPENERS: &[&str] = &[
    "<｜DSML｜ calls>",
    "<｜DSML｜calls>",
    "<｜DSML｜ function_calls>",
    "<｜DSML｜function_calls>",
];
const XML_CALLS_OPENERS: &[&str] = &["<function_calls>"];
const DSML_CALLS_CLOSERS: &[&str] = &[
    "</｜DSML｜ calls>",
    "</｜DSML｜calls>",
    "</｜DSML｜ function_calls>",
    "</｜DSML｜function_calls>",
    "</function_calls>",
];
const DSML_STANDALONE_INVOKE_OPENERS: &[&str] = &["<｜DSML｜ invoke", "<｜DSML｜invoke"];
const XML_STANDALONE_INVOKE_OPENERS: &[&str] = &["<invoke ", "<invoke\t", "<invoke\n"];
const DSML_INVOKE_OPENERS: &[&str] = &["<｜DSML｜ invoke", "<｜DSML｜invoke", "<invoke"];
const DSML_INVOKE_CLOSERS: &[&str] = &["</｜DSML｜ invoke>", "</｜DSML｜invoke>", "</invoke>"];
const DSML_PARAM_OPENERS: &[&str] = &["<｜DSML｜ parameter", "<｜DSML｜parameter", "<parameter"];
const DSML_PARAM_CLOSERS: &[&str] = &[
    "</｜DSML｜ parameter>",
    "</｜DSML｜parameter>",
    "</parameter>",
];
const DSML_ORPHAN_CLOSERS: &[&str] = &[
    "</｜DSML｜ calls>",
    "</｜DSML｜calls>",
    "</｜DSML｜ function_calls>",
    "</｜DSML｜function_calls>",
    "</function_calls>",
    "</｜DSML｜ invoke>",
    "</｜DSML｜invoke>",
    "</invoke>",
    "</tool_call>",
    "</function>",
];

#[derive(Clone, Debug)]
pub struct Dsv41PromptOptions {
    pub tools: Vec<Value>,
    pub enable_thinking: bool,
    pub reasoning_budget: u32,
    pub drop_thinking: bool,
}

impl Default for Dsv41PromptOptions {
    fn default() -> Self {
        Self {
            tools: Vec::new(),
            enable_thinking: true,
            reasoning_budget: 75,
            drop_thinking: false,
        }
    }
}

pub fn normalize_dsv41_budget(raw: Option<&str>) -> u32 {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("minimal") => 15,
        Some("low") => 50,
        Some("medium") => 65,
        Some("max") => 100,
        _ => 75,
    }
}

pub fn extract_dsv41_options(req: &Value, has_grammar: bool) -> Dsv41PromptOptions {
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

    let effort_val = req
        .get("reasoning_effort")
        .or_else(|| req.pointer("/reasoning/effort"))
        .or_else(|| req.pointer("/extra_body/reasoning_effort"))
        .or_else(|| req.pointer("/chat_template_kwargs/reasoning_effort"))
        .or_else(|| req.pointer("/extra_body/chat_template_kwargs/reasoning_effort"));
    let raw_effort = effort_val.and_then(|v| v.as_str());

    let explicit_think = req
        .get("thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            req.get("enable_thinking")
                .or_else(|| req.pointer("/chat_template_kwargs/enable_thinking"))
                .or_else(|| req.pointer("/extra_body/enable_thinking"))
                .or_else(|| req.pointer("/extra_body/chat_template_kwargs/enable_thinking"))
                .and_then(|v| v.as_bool())
        });

    let explicit_zero_budget = req
        .get("thinking_budget_tokens")
        .or_else(|| req.get("thinking_budget"))
        .or_else(|| req.get("thinking_token_budget"))
        .or_else(|| req.get("reasoning_budget_tokens"))
        .or_else(|| req.pointer("/extra_body/thinking_budget_tokens"))
        .or_else(|| req.pointer("/extra_body/thinking_budget"))
        .and_then(|v| v.as_i64())
        == Some(0);

    let enable_thinking = if has_grammar {
        false
    } else if let Some(b) = explicit_think {
        b
    } else if explicit_zero_budget
        || raw_effort
            .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "none" | "off"))
    {
        false
    } else {
        true
    };

    let int_budget = req
        .pointer("/chat_template_kwargs/reasoning_budget")
        .or_else(|| req.pointer("/extra_body/chat_template_kwargs/reasoning_budget"))
        .and_then(|v| v.as_i64())
        .or_else(|| effort_val.and_then(|v| v.as_i64()));

    let reasoning_budget = match int_budget {
        Some(n) => (n.clamp(1, 100)) as u32,
        None => normalize_dsv41_budget(raw_effort),
    };

    let drop_thinking = req
        .get("drop_thinking")
        .or_else(|| req.pointer("/chat_template_kwargs/drop_thinking"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    Dsv41PromptOptions {
        tools,
        enable_thinking,
        reasoning_budget,
        drop_thinking,
    }
}

fn resolve_qualified_name(raw_name: &str, ns: Option<&Value>) -> String {
    let mut ns_name = ns.and_then(|v| {
        v.as_str()
            .or_else(|| v.get("name").and_then(|n| n.as_str()))
    });
    let mut name = raw_name;
    if let Some((prefix, rest)) = raw_name.split_once("::") {
        if ns_name.is_none() {
            ns_name = Some(prefix);
        }
        name = rest;
    }
    match ns_name {
        Some(n) if !n.is_empty() => format!("{n}::{name}"),
        _ => name.to_owned(),
    }
}

fn tool_to_dsv41_json(tool: &Value) -> Option<String> {
    let func = tool.get("function").unwrap_or(tool);
    if func.get("defer_loading").and_then(|v| v.as_bool()) == Some(true) {
        return None;
    }
    let ns_val = tool
        .get("namespace")
        .filter(|v| !v.is_null())
        .or_else(|| func.get("namespace").filter(|v| !v.is_null()));
    let ns_desc = ns_val
        .and_then(|v| v.get("description"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());

    let Some(obj) = func.as_object() else {
        return Some(func.to_string());
    };
    let raw_name = obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let qname = resolve_qualified_name(raw_name, ns_val);

    let mut out = String::from("{");
    let mut first = true;
    let mut wrote_name = false;
    let mut wrote_desc = false;

    for (k, v) in obj {
        if matches!(k.as_str(), "namespace" | "defer_loading" | "strict") {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        let encoded_val = if k == "name" {
            wrote_name = true;
            serde_json::to_string(&qname)
        } else if k == "description" {
            wrote_desc = true;
            if let Some(nd) = ns_desc {
                let merged = format!("{nd}\n{}", v.as_str().unwrap_or(""));
                serde_json::to_string(&merged)
            } else {
                serde_json::to_string(v)
            }
        } else {
            serde_json::to_string(v)
        };
        if let (Ok(ks), Ok(vs)) = (serde_json::to_string(k), encoded_val) {
            out.push_str(&ks);
            out.push_str(": ");
            out.push_str(&vs);
        }
    }
    if !wrote_name && !qname.is_empty() {
        if !first {
            out.push_str(", ");
        }
        first = false;
        if let Ok(vs) = serde_json::to_string(&qname) {
            out.push_str("\"name\": ");
            out.push_str(&vs);
        }
    }
    if !wrote_desc && let Some(nd) = ns_desc {
        if !first {
            out.push_str(", ");
        }
        if let Ok(vs) = serde_json::to_string(&format!("{nd}\n")) {
            out.push_str("\"description\": ");
            out.push_str(&vs);
        }
    }
    out.push('}');
    Some(out)
}

pub fn render_dsv41_tools(tools: &[Value]) -> Option<String> {
    if tools.is_empty() {
        return None;
    }
    let mut schemas = Vec::with_capacity(tools.len());
    for t in tools {
        if let Some(s) = tool_to_dsv41_json(t) {
            schemas.push(s);
        }
    }
    if schemas.is_empty() {
        return None;
    }

    let mut out = String::with_capacity(1024 + schemas.iter().map(|s| s.len() + 1).sum::<usize>());
    out.push_str("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    out.push_str(&schemas.join("\n"));
    out.push_str(
        "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
    );
    Some(out)
}

#[derive(Clone, Debug)]
enum UserBlock {
    Text(String),
    ImagePlaceholder,
    ToolResult { id: String, content: String },
}

#[derive(Clone, Debug)]
struct NormalizedMsg {
    role: String,
    content: String,
    user_blocks: Vec<UserBlock>,
    reasoning: Option<String>,
    tool_calls: Vec<Value>,
    has_tools: bool,
    response_format: Option<Value>,
    task: Option<String>,
    wo_eos: bool,
}

fn join_dsv41_text_blocks(blocks: &[Value]) -> String {
    let mut parts = Vec::with_capacity(blocks.len());
    for b in blocks {
        let ty = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if ty == "text" {
            parts.push(b.get("text").and_then(|v| v.as_str()).unwrap_or("").to_owned());
        } else if ty == "airig_vision_span" {
            parts.push(
                b.get("placeholder")
                    .and_then(|v| v.as_str())
                    .unwrap_or(DSV41_IMG)
                    .to_owned(),
            );
        } else if matches!(ty, "image" | "image_url")
            || b.get("image").is_some()
            || b.get("image_url").is_some()
        {
            parts.push(DSV41_IMG.to_owned());
        } else if let Some(s) = b.as_str() {
            parts.push(s.to_owned());
        } else if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
            parts.push(t.to_owned());
        }
    }
    parts.join("\n\n")
}

fn render_dsv41_content(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(arr) => join_dsv41_text_blocks(arr),
        Value::Null => String::new(),
        other => render_message_text(other),
    }
}

fn extract_user_blocks(msg: &Value) -> Vec<UserBlock> {
    let raw = msg
        .get("content")
        .filter(|v| v.is_array())
        .or_else(|| msg.get("content_blocks").filter(|v| v.is_array()));
    if let Some(Value::Array(arr)) = raw {
        if arr.is_empty()
            && msg.get("content_blocks").is_some_and(|v| v.is_array())
            && let Some(s) = msg.get("content").and_then(|v| v.as_str())
        {
            return vec![UserBlock::Text(s.to_owned())];
        }
        let mut blocks = Vec::with_capacity(arr.len());
        for b in arr {
            let ty = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if ty == "text" {
                blocks.push(UserBlock::Text(
                    b.get("text").and_then(|v| v.as_str()).unwrap_or("").to_owned(),
                ));
            } else if ty == "airig_vision_span" {
                blocks.push(UserBlock::Text(
                    b.get("placeholder")
                        .and_then(|v| v.as_str())
                        .unwrap_or(DSV41_IMG)
                        .to_owned(),
                ));
            } else if matches!(ty, "image" | "image_url")
                || b.get("image").is_some()
                || b.get("image_url").is_some()
            {
                blocks.push(UserBlock::ImagePlaceholder);
            } else if ty == "tool_result" {
                let id = b
                    .get("tool_use_id")
                    .or_else(|| b.get("tool_call_id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let tc = b.get("content").unwrap_or(&Value::Null);
                blocks.push(UserBlock::ToolResult {
                    id,
                    content: render_dsv41_content(tc),
                });
            } else if let Some(s) = b.as_str() {
                blocks.push(UserBlock::Text(s.to_owned()));
            } else {
                blocks.push(UserBlock::Text(format!("[Unsupported {ty}]")));
            }
        }
        blocks
    } else {
        let s = msg
            .get("content")
            .and_then(|v| v.as_str())
            .map(|s| s.to_owned())
            .unwrap_or_else(|| render_dsv41_content(msg.get("content").unwrap_or(&Value::Null)));
        vec![UserBlock::Text(s)]
    }
}

fn tc_id_of(tc: &Value) -> &str {
    tc.get("id")
        .or_else(|| tc.get("tool_call_id"))
        .or_else(|| tc.pointer("/function/id"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
}

fn normalize_messages(
    raw_msgs: &[Value],
    attach_tools_to_system: bool,
    response_format: Option<&Value>,
) -> Vec<NormalizedMsg> {
    let mut merged: Vec<NormalizedMsg> = Vec::with_capacity(raw_msgs.len() + 1);

    for m in raw_msgs {
        let raw_role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let role = if raw_role == "developer" {
            "system"
        } else {
            raw_role
        };

        if role == "tool" {
            let id = m
                .get("tool_call_id")
                .or_else(|| m.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let raw_content = m.get("content").or_else(|| m.get("content_blocks"));
            let content = match raw_content {
                None => String::new(),
                Some(Value::Null) => {
                    if m.get("content").is_some() {
                        "None".to_owned()
                    } else {
                        String::new()
                    }
                }
                Some(other) => render_dsv41_content(other),
            };
            let tblock = UserBlock::ToolResult { id, content };
            if let Some(prev) = merged.last_mut()
                && prev.role == "user"
            {
                prev.user_blocks.push(tblock);
            } else {
                merged.push(NormalizedMsg {
                    role: "user".to_owned(),
                    content: String::new(),
                    user_blocks: vec![tblock],
                    reasoning: None,
                    tool_calls: Vec::new(),
                    has_tools: false,
                    response_format: None,
                    task: None,
                    wo_eos: false,
                });
            }
            continue;
        }

        if role == "user" {
            let blocks = extract_user_blocks(m);
            let task = m.get("task").and_then(|v| v.as_str()).map(|s| s.to_owned());
            if let Some(prev) = merged.last_mut()
                && prev.role == "user"
                && prev.task.is_none()
            {
                prev.user_blocks.extend(blocks);
                if task.is_some() {
                    prev.task = task;
                }
            } else {
                merged.push(NormalizedMsg {
                    role: "user".to_owned(),
                    content: String::new(),
                    user_blocks: blocks,
                    reasoning: None,
                    tool_calls: Vec::new(),
                    has_tools: false,
                    response_format: None,
                    task,
                    wo_eos: false,
                });
            }
            continue;
        }

        if role == "assistant" {
            let mut content = m
                .get("content")
                .map(render_dsv41_content)
                .or_else(|| m.get("content_blocks").map(render_dsv41_content))
                .unwrap_or_default();
            let mut reasoning = m
                .get("reasoning_content")
                .or_else(|| m.get("reasoning"))
                .or_else(|| m.get("reasoning_text"))
                .or_else(|| m.get("thinking"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_owned());
            if reasoning.is_none()
                && let Some(end_idx) = find_unquoted_end_think(&content)
            {
                let before = &content[..end_idx];
                let r = before.rsplit("<think>").next().unwrap_or(before).to_owned();
                let after = content[end_idx + "</think>".len()..].to_owned();
                reasoning = Some(r);
                content = after;
            }
            let tool_calls = m
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let task = m.get("task").and_then(|v| v.as_str()).map(|s| s.to_owned());
            let wo_eos = m.get("wo_eos").and_then(|v| v.as_bool()).unwrap_or(false);
            merged.push(NormalizedMsg {
                role: "assistant".to_owned(),
                content,
                user_blocks: Vec::new(),
                reasoning,
                tool_calls,
                has_tools: false,
                response_format: None,
                task,
                wo_eos,
            });
            continue;
        }

        let content = m
            .get("content")
            .map(render_dsv41_content)
            .or_else(|| m.get("content_blocks").map(render_dsv41_content))
            .unwrap_or_default();
        let has_msg_tools = m
            .get("tools")
            .and_then(|v| v.as_array())
            .is_some_and(|a| !a.is_empty());
        let msg_rf = m.get("response_format").filter(|v| !v.is_null()).cloned();
        let task = m.get("task").and_then(|v| v.as_str()).map(|s| s.to_owned());
        merged.push(NormalizedMsg {
            role: role.to_owned(),
            content,
            user_blocks: Vec::new(),
            reasoning: None,
            tool_calls: Vec::new(),
            has_tools: has_msg_tools,
            response_format: msg_rf,
            task,
            wo_eos: false,
        });
    }

    if attach_tools_to_system || response_format.is_some() {
        if merged.first().is_none_or(|m| m.role != "system") {
            merged.insert(
                0,
                NormalizedMsg {
                    role: "system".to_owned(),
                    content: String::new(),
                    user_blocks: Vec::new(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    has_tools: false,
                    response_format: None,
                    task: None,
                    wo_eos: false,
                },
            );
        }
        if attach_tools_to_system && !merged[0].has_tools {
            merged[0].has_tools = true;
        }
        if let Some(rf) = response_format
            && merged[0].response_format.is_none()
        {
            merged[0].response_format = Some(rf.clone());
        }
    }

    // Reorder multi-tool results to match preceding assistant tool_calls order.
    let mut last_tc_ids: Vec<String> = Vec::new();
    for m in &mut merged {
        if m.role == "assistant" && !m.tool_calls.is_empty() {
            last_tc_ids = m
                .tool_calls
                .iter()
                .map(|tc| tc_id_of(tc).to_owned())
                .collect();
        } else if m.role == "user" && !last_tc_ids.is_empty() {
            let mut tr_indices = Vec::new();
            for (bi, b) in m.user_blocks.iter().enumerate() {
                if matches!(b, UserBlock::ToolResult { .. }) {
                    tr_indices.push(bi);
                }
            }
            if tr_indices.len() > 1 {
                let mut tr_blocks: Vec<(usize, UserBlock)> = tr_indices
                    .iter()
                    .map(|&bi| {
                        let order = match &m.user_blocks[bi] {
                            UserBlock::ToolResult { id, .. } if !id.is_empty() => last_tc_ids
                                .iter()
                                .position(|tc_id| !tc_id.is_empty() && tc_id == id)
                                .unwrap_or(0),
                            _ => 0,
                        };
                        (order, m.user_blocks[bi].clone())
                    })
                    .collect();
                tr_blocks.sort_by_key(|(ord, _)| *ord);
                for (&bi, (_, block)) in tr_indices.iter().zip(tr_blocks.into_iter()) {
                    m.user_blocks[bi] = block;
                }
            }
        }
    }

    merged
}

fn append_dsv41_assistant_tool_calls(tool_calls: &[Value], out: &mut String) {
    if tool_calls.is_empty() {
        return;
    }
    out.push_str("\n\n<");
    out.push_str(DSV41_DSML);
    out.push_str(" calls>\n");
    for (ti, tc) in tool_calls.iter().enumerate() {
        if ti > 0 {
            out.push('\n');
        }
        let func = tc.get("function").unwrap_or(tc);
        let raw_name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let ns_val = tc
            .get("namespace")
            .filter(|v| !v.is_null())
            .or_else(|| func.get("namespace").filter(|v| !v.is_null()));
        let qname = resolve_qualified_name(raw_name, ns_val);

        out.push('<');
        out.push_str(DSV41_DSML);
        out.push_str(" invoke name=\"");
        out.push_str(&qname);
        out.push_str("\">\n");

        if let Some(args) = func.get("arguments") {
            let mut pairs: Vec<(String, Value)> = Vec::new();
            match args {
                Value::Object(map) => {
                    for (k, v) in map {
                        pairs.push((k.clone(), v.clone()));
                    }
                }
                Value::String(raw) => {
                    if let Some(ordered) = parse_ordered_json_object_str(raw) {
                        pairs = ordered;
                    } else if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw) {
                        for (k, v) in map {
                            pairs.push((k, v));
                        }
                    }
                }
                other if !other.is_null() => {
                    pairs.push(("arguments".to_owned(), other.clone()));
                }
                _ => {}
            }
            for (pi, (k, v)) in pairs.iter().enumerate() {
                if pi > 0 {
                    out.push('\n');
                }
                out.push('<');
                out.push_str(DSV41_DSML);
                out.push_str(" parameter name=\"");
                out.push_str(k);
                match v {
                    Value::String(s) => {
                        out.push_str("\" string=\"true\">");
                        out.push_str(s);
                    }
                    other => {
                        out.push_str("\" string=\"false\">");
                        if let Ok(js) = serde_json::to_string(other) {
                            out.push_str(&js);
                        }
                    }
                }
                out.push_str("</");
                out.push_str(DSV41_DSML);
                out.push_str(" parameter>");
            }
        }
        out.push('\n');
        out.push_str("</");
        out.push_str(DSV41_DSML);
        out.push_str(" invoke>");
    }
    out.push_str("\n</");
    out.push_str(DSV41_DSML);
    out.push_str(" calls>");
}

fn compute_last_user_idx(msgs: &[NormalizedMsg]) -> isize {
    let mut last_user = -1isize;
    for (idx, m) in msgs.iter().enumerate() {
        let starts_turn = if m.role == "system" && idx > 0 {
            true
        } else if m.role == "user" {
            if m.user_blocks.is_empty() {
                true
            } else {
                m.user_blocks
                    .iter()
                    .any(|b| matches!(b, UserBlock::Text(_) | UserBlock::ImagePlaceholder))
            }
        } else {
            false
        };
        if starts_turn {
            last_user = idx as isize;
        }
    }
    last_user
}

fn append_dsv41_messages_body(
    msgs: &[NormalizedMsg],
    tools_block: Option<&str>,
    enable_thinking: bool,
    reasoning_budget: u32,
    effective_drop: bool,
    emit_bos_and_sys_header: bool,
    add_generation_prompt: bool,
    out: &mut String,
) {
    let budget = reasoning_budget.clamp(1, 100);
    let last_user = compute_last_user_idx(msgs);
    let n = msgs.len();

    if emit_bos_and_sys_header {
        out.push_str(DSV41_BOS);
    }

    for (idx, m) in msgs.iter().enumerate() {
        if idx == 0 && emit_bos_and_sys_header {
            if enable_thinking || m.role == "system" {
                out.push_str(DSV41_SYS);
            }
            if enable_thinking {
                out.push_str(&format!(
                    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                ));
            }
        }

        match m.role.as_str() {
            "system" => {
                if idx > 0 {
                    out.push_str(DSV41_SYS);
                }
                out.push_str(&m.content);
                if m.has_tools
                    && let Some(tb) = tools_block
                {
                    out.push_str("\n\n");
                    out.push_str(tb);
                }
                if let Some(ref rf) = m.response_format
                    && let Ok(js) = serde_json::to_string(rf)
                {
                    out.push_str(
                        "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n",
                    );
                    out.push_str(&js);
                }
            }
            "user" => {
                out.push_str(DSV41_USER);
                for (bi, b) in m.user_blocks.iter().enumerate() {
                    if bi > 0 {
                        out.push_str("\n\n");
                    }
                    match b {
                        UserBlock::Text(s) => out.push_str(s),
                        UserBlock::ImagePlaceholder => out.push_str(DSV41_IMG),
                        UserBlock::ToolResult { content, .. } => {
                            out.push_str("<tool_result>");
                            out.push_str(content);
                            out.push_str("</tool_result>");
                        }
                    }
                }
            }
            "latest_reminder" => {
                out.push_str(DSV41_REMINDER);
                out.push_str(&m.content);
            }
            "assistant" => {
                let prev_has_task = idx > 0 && msgs[idx - 1].task.is_some();
                if enable_thinking && !prev_has_task && (!effective_drop || (idx as isize) > last_user)
                {
                    if let Some(ref r) = m.reasoning {
                        out.push_str(r);
                    }
                    out.push_str("</think>");
                }
                out.push_str(&m.content);
                append_dsv41_assistant_tool_calls(&m.tool_calls, out);
                if !m.wo_eos {
                    out.push_str(DSV41_EOS);
                }
            }
            other => {
                out.push_str("<｜");
                out.push_str(other);
                out.push_str("｜>");
                out.push_str(&m.content);
            }
        }

        let is_last = idx + 1 == n;
        let next_needs_transition =
            is_last || matches!(msgs[idx + 1].role.as_str(), "assistant" | "latest_reminder");
        if next_needs_transition {
            if let Some(ref task) = m.task {
                let task_tok = match task.as_str() {
                    "action" => "<｜action｜>",
                    "query" => "<｜query｜>",
                    "authority" => "<｜authority｜>",
                    "domain" => "<｜domain｜>",
                    "title" => "<｜title｜>",
                    "read_url" => "<｜read_url｜>",
                    _ => "",
                };
                if task == "action" {
                    out.push_str(DSV41_ASST);
                    out.push_str(if enable_thinking { "<think>" } else { "</think>" });
                }
                out.push_str(task_tok);
            } else if (m.role == "user" || (m.role == "system" && idx > 0))
                && (add_generation_prompt || !is_last)
            {
                out.push_str(DSV41_ASST);
                if enable_thinking && (!effective_drop || (idx as isize) >= last_user) {
                    out.push_str("<think>");
                } else {
                    out.push_str("</think>");
                }
            }
        }
    }
}

/// Exact Rust implementation of the `DeepSeek-V4.1-Flash-1214` GGUF `tokenizer.chat_template`.
pub fn format_dsv41_prompt(
    messages: &[Value],
    opts: &Dsv41PromptOptions,
    add_generation_prompt: bool,
) -> String {
    let tools_block = render_dsv41_tools(&opts.tools);
    let msgs = normalize_messages(messages, tools_block.is_some(), None);
    let effective_drop = opts.drop_thinking && tools_block.is_none();

    let mut out = String::with_capacity(4096);
    if msgs.is_empty() {
        out.push_str(DSV41_BOS);
        if opts.enable_thinking {
            let budget = opts.reasoning_budget.clamp(1, 100);
            out.push_str(DSV41_SYS);
            out.push_str(&format!(
                "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            ));
        }
        return out;
    }

    append_dsv41_messages_body(
        &msgs,
        tools_block.as_deref(),
        opts.enable_thinking,
        opts.reasoning_budget,
        effective_drop,
        true,
        add_generation_prompt,
        &mut out,
    );
    out
}

pub fn format_dsv41_prompt_opens_think(messages: &[Value], opts: &Dsv41PromptOptions) -> bool {
    format_dsv41_prompt(messages, opts, true).ends_with("<think>")
}

/// Format only the new tail messages + generation prompt for CoW-forked child workers.
pub fn format_dsv41_fork_delta(
    messages: &[Value],
    opts: &Dsv41PromptOptions,
    add_generation_prompt: bool,
) -> String {
    let msgs = normalize_messages(messages, false, None);
    let mut out = String::with_capacity(1024);
    append_dsv41_messages_body(
        &msgs,
        None,
        opts.enable_thinking,
        opts.reasoning_budget,
        false,
        false,
        add_generation_prompt,
        &mut out,
    );
    out
}

/// Format new tail messages after `prev_assistant` for DeepSeek-V4.1 transcript delta caching,
/// preserving `tool_call_id` ordering when `tail_messages` starts with parallel tool results.
pub fn format_dsv41_tail_messages(
    prev_assistant: Option<&Value>,
    tail_messages: &[Value],
    opts: &Dsv41PromptOptions,
    add_generation_prompt: bool,
) -> String {
    if let Some(prev) = prev_assistant
        && prev.get("role").and_then(|v| v.as_str()) == Some("assistant")
        && tail_messages
            .first()
            .and_then(|m| m.get("role"))
            .and_then(|v| v.as_str())
            == Some("tool")
    {
        let prev_norm = normalize_messages(std::slice::from_ref(prev), false, None);
        let mut prefix_only = String::with_capacity(256);
        append_dsv41_messages_body(
            &prev_norm,
            None,
            opts.enable_thinking,
            opts.reasoning_budget,
            false,
            false,
            false,
            &mut prefix_only,
        );

        let mut combined = Vec::with_capacity(1 + tail_messages.len());
        combined.push(prev.clone());
        combined.extend_from_slice(tail_messages);
        let comb_norm = normalize_messages(&combined, false, None);
        let mut full = String::with_capacity(prefix_only.len() + 1024);
        append_dsv41_messages_body(
            &comb_norm,
            None,
            opts.enable_thinking,
            opts.reasoning_budget,
            false,
            false,
            add_generation_prompt,
            &mut full,
        );

        if let Some(stripped) = full.strip_prefix(&prefix_only) {
            return stripped.to_owned();
        }
    }
    format_dsv41_fork_delta(tail_messages, opts, add_generation_prompt)
}

#[derive(Clone, PartialEq, Eq)]
enum Dsv41ParserState {
    InThink,
    InContent,
    InDsmlCalls,
    InDirectToolCall { tool_name: String },
    InXmlToolCall { closer: &'static str },
}

enum ContentScanOutcome {
    Transition {
        pos: usize,
        consume_len: usize,
        next_state: Dsv41ParserState,
    },
    SwallowOrphanCloser {
        pos: usize,
        consume_len: usize,
    },
    EmitPrefix {
        safe_len: usize,
    },
}

#[inline]
fn is_tool_tag_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
fn is_tool_tag_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':')
}

fn parse_leading_tool_ident_tag(s: &str) -> Option<(&str, usize)> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'<') || bytes.len() < 3 {
        return None;
    }
    if !is_tool_tag_ident_start(bytes[1]) {
        return None;
    }
    let mut end = 2usize;
    while end < bytes.len() && end <= 65 && is_tool_tag_ident_char(bytes[end]) {
        end += 1;
    }
    if end <= 65 && bytes.get(end) == Some(&b'>') {
        Some((&s[1..end], end + 1))
    } else {
        None
    }
}

fn holdback_prefix_len(s: &str, patterns: &[&str]) -> usize {
    let mut max_keep = 0usize;
    for pat in patterns {
        let max_len = (pat.len().saturating_sub(1)).min(s.len());
        for k in 1..=max_len {
            let start = s.len() - k;
            if s.is_char_boundary(start) && pat.starts_with(&s[start..]) {
                max_keep = max_keep.max(k);
            }
        }
    }
    max_keep
}

fn find_earliest_of<'a>(s: &str, patterns: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &pat in patterns {
        if let Some(pos) = s.find(pat)
            && best.is_none_or(|(bpos, _)| pos < bpos)
        {
            best = Some((pos, pat));
        }
    }
    best
}

fn find_earliest_invoke_opener<'a>(s: &str) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &pat in DSML_INVOKE_OPENERS {
        let mut search_from = 0usize;
        while let Some(rel) = s[search_from..].find(pat) {
            let pos = search_from + rel;
            let after_idx = pos + pat.len();
            let boundary_ok = if pat == "<invoke" {
                s.as_bytes()
                    .get(after_idx)
                    .is_some_and(|b| b.is_ascii_whitespace())
            } else {
                true
            };
            if boundary_ok {
                if best.is_none_or(|(bpos, _)| pos < bpos) {
                    best = Some((pos, pat));
                }
                break;
            }
            search_from = after_idx;
        }
    }
    best
}

fn find_earliest_param_opener<'a>(s: &str) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &pat in DSML_PARAM_OPENERS {
        let mut search_from = 0usize;
        while let Some(rel) = s[search_from..].find(pat) {
            let pos = search_from + rel;
            let after_idx = pos + pat.len();
            let boundary_ok = s
                .as_bytes()
                .get(after_idx)
                .is_some_and(|b| b.is_ascii_whitespace() || *b == b'=');
            if boundary_ok {
                if best.is_none_or(|(bpos, _)| pos < bpos) {
                    best = Some((pos, pat));
                }
                break;
            }
            search_from = after_idx;
        }
    }
    best
}

fn find_tag_end_respecting_quotes(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut quote: Option<u8> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) => {
                if b == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if b == q {
                    quote = None;
                }
            }
            None => {
                if b == b'"' || b == b'\'' {
                    quote = Some(b);
                } else if b == b'>' {
                    return Some(i);
                }
            }
        }
        i += 1;
    }
    None
}

fn parse_xml_attr(attrs: &str, key: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let k_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let k = &attrs[k_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let val = if bytes[i] == b'"' || bytes[i] == b'\'' {
            let q = bytes[i];
            i += 1;
            let v_start = i;
            while i < bytes.len() && bytes[i] != q {
                i += 1;
            }
            let v = &attrs[v_start..i];
            if i < bytes.len() {
                i += 1;
            }
            v
        } else {
            let v_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            &attrs[v_start..i]
        };
        if k == key {
            return Some(val.to_owned());
        }
    }
    None
}

pub struct Dsv41StreamParser {
    state: Dsv41ParserState,
    tools_enabled: bool,
    buf: String,
    last_think_byte: Option<u8>,
    pending_ws: String,
    saw_content: bool,
    schema: ToolSchemaIndex,
    explicit_types: HashMap<String, HashMap<String, String>>,
    id_seed: u64,
    tool_call_count: usize,
    had_truncated_tool_call: bool,
}

impl Dsv41StreamParser {
    pub fn new(prompt_opens_think: bool, tools: &[Value], id_seed: u64) -> Self {
        let mut explicit_types = HashMap::new();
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
                    } else if let Some(arr) = pv.get("type").and_then(|v| v.as_array())
                        && let Some(first_non_null) =
                            arr.iter().filter_map(|v| v.as_str()).find(|&s| s != "null")
                    {
                        props_map.insert(pk.clone(), first_non_null.to_owned());
                    }
                }
            }
            let clean = name.strip_prefix("tools.").unwrap_or(name);
            explicit_types.insert(clean.to_owned(), props_map.clone());
            explicit_types.insert(name.to_owned(), props_map);
        }

        Self {
            state: if prompt_opens_think {
                Dsv41ParserState::InThink
            } else {
                Dsv41ParserState::InContent
            },
            tools_enabled: !tools.is_empty(),
            buf: String::new(),
            last_think_byte: None,
            pending_ws: String::new(),
            saw_content: false,
            schema: ToolSchemaIndex::from_tools(tools),
            explicit_types,
            id_seed,
            tool_call_count: 0,
            had_truncated_tool_call: false,
        }
    }

    pub fn tool_call_count(&self) -> usize {
        self.tool_call_count
    }

    pub fn had_truncated_tool_call(&self) -> bool {
        self.had_truncated_tool_call
    }

    pub fn push(&mut self, delta: &str) -> Vec<ParsedDelta> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        self.drain_ready(false)
    }

    pub fn finish(&mut self) -> Vec<ParsedDelta> {
        self.drain_ready(true)
    }

    pub fn parse_full(
        raw: &str,
        prompt_opens_think: bool,
        tools: &[Value],
        id_seed: u64,
    ) -> ParsedFullOutput {
        let mut p = Self::new(prompt_opens_think, tools, id_seed);
        let mut out = ParsedFullOutput::default();
        let mut deltas = p.push(raw);
        deltas.extend(p.finish());
        for d in deltas {
            match d {
                ParsedDelta::Reasoning(r) => out.reasoning.push_str(&r),
                ParsedDelta::Content(c) => out.content.push_str(&c),
                ParsedDelta::ToolCall(tc) => out.tool_calls.push(tc),
            }
        }
        out.truncated_tool_call = p.had_truncated_tool_call();
        out
    }

    fn emit_content_segment(&mut self, raw: &str, trim_trailing: bool, out: &mut Vec<ParsedDelta>) {
        if raw.is_empty() {
            if trim_trailing {
                self.pending_ws.clear();
            }
            return;
        }
        let body = if !self.saw_content {
            raw.trim_start()
        } else {
            raw
        };
        let Some(last_non_ws) = body.char_indices().rfind(|(_, ch)| !ch.is_whitespace()) else {
            if self.saw_content && !trim_trailing {
                self.pending_ws.push_str(raw);
            }
            if trim_trailing {
                self.pending_ws.clear();
            }
            return;
        };
        let end = last_non_ws.0 + last_non_ws.1.len_utf8();
        let prefix = if self.saw_content {
            std::mem::take(&mut self.pending_ws)
        } else {
            self.pending_ws.clear();
            String::new()
        };
        let mut chunk = String::with_capacity(prefix.len() + end);
        chunk.push_str(&prefix);
        chunk.push_str(&body[..end]);
        self.saw_content = true;
        out.push(ParsedDelta::Content(chunk));
        if !trim_trailing && end < body.len() {
            self.pending_ws.push_str(&body[end..]);
        }
    }

    fn scan_content_for_tool_opener(&self, eof: bool) -> ContentScanOutcome {
        let mut search_from = 0usize;
        while let Some(rel_lt) = self.buf[search_from..].find('<') {
            let lt = search_from + rel_lt;
            let tail = &self.buf[lt..];

            // 1. Orphan DSML / XML closing tags right after an already-emitted tool call.
            if (self.tool_call_count > 0 && self.buf[..lt].trim().is_empty())
                || tail.starts_with("</｜DSML｜")
            {
                for &pat in DSML_ORPHAN_CLOSERS {
                    if !self.tools_enabled && !pat.contains(DSV41_DSML) {
                        continue;
                    }
                    if tail.starts_with(pat) {
                        return ContentScanOutcome::SwallowOrphanCloser {
                            pos: lt,
                            consume_len: pat.len(),
                        };
                    }
                    if !eof && pat.starts_with(tail) {
                        return ContentScanOutcome::EmitPrefix { safe_len: lt };
                    }
                }
            }

            // 2. Canonical DSML calls wrapper (always active) + XML `<function_calls>` (when tools active).
            for &pat in DSML_CALLS_OPENERS {
                if tail.starts_with(pat) {
                    return ContentScanOutcome::Transition {
                        pos: lt,
                        consume_len: pat.len(),
                        next_state: Dsv41ParserState::InDsmlCalls,
                    };
                }
                if !eof && pat.starts_with(tail) {
                    return ContentScanOutcome::EmitPrefix { safe_len: lt };
                }
            }
            if self.tools_enabled {
                for &pat in XML_CALLS_OPENERS {
                    if tail.starts_with(pat) {
                        return ContentScanOutcome::Transition {
                            pos: lt,
                            consume_len: pat.len(),
                            next_state: Dsv41ParserState::InDsmlCalls,
                        };
                    }
                    if !eof && pat.starts_with(tail) {
                        return ContentScanOutcome::EmitPrefix { safe_len: lt };
                    }
                }
            }

            // 3. Standalone `<｜DSML｜ invoke` / `<invoke name=` without outer `<｜DSML｜ calls>`.
            for &pat in DSML_STANDALONE_INVOKE_OPENERS {
                if tail.starts_with(pat) {
                    return ContentScanOutcome::Transition {
                        pos: lt,
                        consume_len: 0,
                        next_state: Dsv41ParserState::InDsmlCalls,
                    };
                }
                if !eof && pat.starts_with(tail) {
                    return ContentScanOutcome::EmitPrefix { safe_len: lt };
                }
            }
            if self.tools_enabled {
                for &pat in XML_STANDALONE_INVOKE_OPENERS {
                    if tail.starts_with(pat) {
                        return ContentScanOutcome::Transition {
                            pos: lt,
                            consume_len: 0,
                            next_state: Dsv41ParserState::InDsmlCalls,
                        };
                    }
                    if !eof && pat.starts_with(tail) {
                        return ContentScanOutcome::EmitPrefix { safe_len: lt };
                    }
                }

                // 4. Qwen / ShareGPT `<tool_call>` or standalone `<function=NAME>`.
                if tail.starts_with("<tool_call>") {
                    return ContentScanOutcome::Transition {
                        pos: lt,
                        consume_len: "<tool_call>".len(),
                        next_state: Dsv41ParserState::InXmlToolCall {
                            closer: "</tool_call>",
                        },
                    };
                }
                if !eof && "<tool_call>".starts_with(tail) {
                    return ContentScanOutcome::EmitPrefix { safe_len: lt };
                }
                if tail.starts_with("<function=") {
                    return ContentScanOutcome::Transition {
                        pos: lt,
                        consume_len: 0,
                        next_state: Dsv41ParserState::InXmlToolCall {
                            closer: "</function>",
                        },
                    };
                }
                if !eof && "<function=".starts_with(tail) {
                    return ContentScanOutcome::EmitPrefix { safe_len: lt };
                }
            }

            // 5. Direct tool-name XML opener (`<bash>\n<parameter name="command">...</｜DSML｜ parameter>`),
            //    commonly emitted by LoRA/abliterated adapters or after forced `</think>` close.
            let t_bytes = tail.as_bytes();
            if t_bytes.len() == 1 {
                if !eof {
                    return ContentScanOutcome::EmitPrefix { safe_len: lt };
                }
            } else if is_tool_tag_ident_start(t_bytes[1]) {
                let mut end = 2usize;
                while end < t_bytes.len() && end <= 65 && is_tool_tag_ident_char(t_bytes[end]) {
                    end += 1;
                }
                if end == t_bytes.len() && end <= 65 {
                    if !eof && self.tools_enabled {
                        return ContentScanOutcome::EmitPrefix { safe_len: lt };
                    }
                } else if end <= 65 && t_bytes.get(end) == Some(&b'>') {
                    let ident = &tail[1..end];
                    if !ident.eq_ignore_ascii_case("think") {
                        let tag_len = end + 1;
                        let after_ws =
                            tail[tag_len..].trim_start_matches(|c: char| c.is_ascii_whitespace());
                        let clean_ident = ident.strip_prefix("tools.").unwrap_or(ident);
                        let is_known_tool = self.explicit_types.contains_key(clean_ident)
                            || self.explicit_types.contains_key(ident);
                        let self_closer = format!("</{ident}>");
                        let known_pats: [&str; 4] = [
                            "<parameter",
                            "<｜DSML｜",
                            "</｜DSML｜",
                            self_closer.as_str(),
                        ];
                        let unknown_enabled_pats: [&str; 5] = [
                            "<｜DSML｜",
                            "</｜DSML｜",
                            "<parameter name=",
                            "<parameter\tname=",
                            "<parameter=",
                        ];
                        let dsml_only_pats: [&str; 2] = ["<｜DSML｜", "</｜DSML｜"];
                        let follow_pats: &[&str] = if is_known_tool {
                            &known_pats
                        } else if self.tools_enabled {
                            &unknown_enabled_pats
                        } else {
                            &dsml_only_pats
                        };
                        if follow_pats.iter().any(|p| after_ws.starts_with(p)) {
                            let norm_name = self.schema.normalize_tool_name(ident);
                            if !norm_name.is_empty() {
                                return ContentScanOutcome::Transition {
                                    pos: lt,
                                    consume_len: tag_len,
                                    next_state: Dsv41ParserState::InDirectToolCall {
                                        tool_name: norm_name,
                                    },
                                };
                            }
                        } else if !eof && follow_pats.iter().any(|p| p.starts_with(after_ws)) {
                            return ContentScanOutcome::EmitPrefix { safe_len: lt };
                        }
                    }
                }
            }

            search_from = lt + 1;
        }
        ContentScanOutcome::EmitPrefix {
            safe_len: self.buf.len(),
        }
    }

    fn drain_ready(&mut self, eof: bool) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        loop {
            match self.state.clone() {
                Dsv41ParserState::InThink => {
                    if let Some(idx) = self.buf.find("</think>") {
                        let after = idx + "</think>".len();
                        let prev_b = if idx > 0 {
                            Some(self.buf.as_bytes()[idx - 1])
                        } else {
                            self.last_think_byte
                        };
                        if let Some(q) = prev_b.filter(|&b| is_think_quote_byte(b)) {
                            if after == self.buf.len() && !eof {
                                break;
                            }
                            if after < self.buf.len() && self.buf.as_bytes()[after] == q {
                                let r = self.buf[..after + 1].to_owned();
                                self.buf.drain(..after + 1);
                                self.last_think_byte = Some(q);
                                out.push(ParsedDelta::Reasoning(r));
                                continue;
                            }
                        }
                        if idx > 0 {
                            let r = self.buf[..idx].to_owned();
                            out.push(ParsedDelta::Reasoning(r));
                        }
                        self.buf.drain(..after);
                        self.state = Dsv41ParserState::InContent;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        holdback_prefix_len(&self.buf, &["</think>"])
                    };
                    let safe_len = self.buf.len() - keep;
                    if safe_len > 0 && self.buf.is_char_boundary(safe_len) {
                        let r = self.buf[..safe_len].to_owned();
                        self.buf.drain(..safe_len);
                        if let Some(&b) = r.as_bytes().last() {
                            self.last_think_byte = Some(b);
                        }
                        out.push(ParsedDelta::Reasoning(r));
                    }
                    break;
                }
                Dsv41ParserState::InContent => match self.scan_content_for_tool_opener(eof) {
                    ContentScanOutcome::Transition {
                        pos,
                        consume_len,
                        next_state,
                    } => {
                        let before = self.buf[..pos].to_owned();
                        self.emit_content_segment(&before, true, &mut out);
                        self.buf.drain(..pos + consume_len);
                        self.state = next_state;
                    }
                    ContentScanOutcome::SwallowOrphanCloser { pos, consume_len } => {
                        let before = self.buf[..pos].to_owned();
                        self.emit_content_segment(&before, true, &mut out);
                        self.buf.drain(..pos + consume_len);
                    }
                    ContentScanOutcome::EmitPrefix { safe_len } => {
                        if safe_len > 0 && self.buf.is_char_boundary(safe_len) {
                            let seg = self.buf[..safe_len].to_owned();
                            self.buf.drain(..safe_len);
                            let trim_end = eof && self.buf.is_empty();
                            self.emit_content_segment(&seg, trim_end, &mut out);
                        } else if eof && self.buf.is_empty() {
                            self.pending_ws.clear();
                        }
                        break;
                    }
                },
                Dsv41ParserState::InDsmlCalls => {
                    let closer_match = find_earliest_of(&self.buf, DSML_CALLS_CLOSERS);
                    let search_end = closer_match.map(|(p, _)| p).unwrap_or(self.buf.len());
                    if let Some((inv_end, inv_closer)) =
                        find_earliest_of(&self.buf[..search_end], DSML_INVOKE_CLOSERS)
                    {
                        let block = self.buf[..inv_end].to_owned();
                        self.buf.drain(..inv_end + inv_closer.len());
                        if let Some(tc) = self.parse_dsml_invoke(&block) {
                            out.push(ParsedDelta::ToolCall(tc));
                        }
                        continue;
                    }
                    if let Some((close_pos, close_pat)) = closer_match {
                        let rem = self.buf[..close_pos].to_owned();
                        self.buf.drain(..close_pos + close_pat.len());
                        if !rem.trim().is_empty()
                            && let Some(tc) = self.parse_dsml_invoke(&rem)
                        {
                            out.push(ParsedDelta::ToolCall(tc));
                        }
                        self.pending_ws.clear();
                        self.state = Dsv41ParserState::InContent;
                        continue;
                    }
                    if eof && !self.buf.is_empty() {
                        let rem = std::mem::take(&mut self.buf);
                        if !rem.trim().is_empty() {
                            // Never execute a half-generated, unclosed `<｜DSML｜ invoke>` truncated
                            // by `max_tokens` or `detect_content_loop`: mark truncated so the turn
                            // runner asks for a clean retry without corrupting workspace files.
                            self.had_truncated_tool_call = true;
                        }
                        self.pending_ws.clear();
                        self.state = Dsv41ParserState::InContent;
                    }
                    break;
                }
                Dsv41ParserState::InDirectToolCall { tool_name } => {
                    let close_self = format!("</{tool_name}>");
                    let close_prefixed = format!("</tools.{tool_name}>");
                    let mut best_close: Option<(usize, usize, bool)> = None;
                    for (pat, stay_in_dsml) in [
                        (close_self.as_str(), false),
                        (close_prefixed.as_str(), false),
                        ("</｜DSML｜ invoke>", true),
                        ("</｜DSML｜invoke>", true),
                        ("</invoke>", true),
                        ("</function>", false),
                        ("</tool_call>", false),
                        ("</｜DSML｜ calls>", false),
                        ("</｜DSML｜calls>", false),
                        ("</｜DSML｜ function_calls>", false),
                        ("</｜DSML｜function_calls>", false),
                        ("</function_calls>", false),
                    ] {
                        if let Some(pos) = self.buf.find(pat)
                            && best_close.is_none_or(|(bp, _, _)| pos < bp)
                        {
                            best_close = Some((pos, pat.len(), stay_in_dsml));
                        }
                    }
                    if let Some((close_pos, close_len, stay_in_dsml)) = best_close {
                        let body = self.buf[..close_pos].to_owned();
                        self.buf.drain(..close_pos + close_len);
                        if let Some(tc) = self.build_tool_call_from_params(&tool_name, &body) {
                            out.push(ParsedDelta::ToolCall(tc));
                        }
                        self.pending_ws.clear();
                        self.state = if stay_in_dsml {
                            Dsv41ParserState::InDsmlCalls
                        } else {
                            Dsv41ParserState::InContent
                        };
                        continue;
                    }
                    if eof && !self.buf.is_empty() {
                        let body = std::mem::take(&mut self.buf);
                        if !body.trim().is_empty() {
                            self.had_truncated_tool_call = true;
                        }
                        self.pending_ws.clear();
                        self.state = Dsv41ParserState::InContent;
                    }
                    break;
                }
                Dsv41ParserState::InXmlToolCall { closer } => {
                    let mut best_close: Option<(usize, usize, bool)> = None;
                    for (pat, stay_in_dsml) in [
                        (closer, false),
                        ("</tool_call>", false),
                        ("</｜DSML｜ invoke>", true),
                        ("</｜DSML｜invoke>", true),
                        ("</invoke>", true),
                        ("</｜DSML｜ calls>", false),
                        ("</｜DSML｜calls>", false),
                        ("</｜DSML｜ function_calls>", false),
                        ("</｜DSML｜function_calls>", false),
                        ("</function_calls>", false),
                    ] {
                        if let Some(pos) = self.buf.find(pat)
                            && best_close.is_none_or(|(bp, _, _)| pos < bp)
                        {
                            best_close = Some((pos, pat.len(), stay_in_dsml));
                        }
                    }
                    if let Some((close_pos, close_len, stay_in_dsml)) = best_close {
                        let body = self.buf[..close_pos].to_owned();
                        self.buf.drain(..close_pos + close_len);
                        if let Some(tc) = self.parse_xml_or_json_tool_body(&body) {
                            out.push(ParsedDelta::ToolCall(tc));
                        }
                        self.pending_ws.clear();
                        self.state = if stay_in_dsml {
                            Dsv41ParserState::InDsmlCalls
                        } else {
                            Dsv41ParserState::InContent
                        };
                        continue;
                    }
                    if eof && !self.buf.is_empty() {
                        let body = std::mem::take(&mut self.buf);
                        if !body.trim().is_empty() {
                            self.had_truncated_tool_call = true;
                        }
                        self.pending_ws.clear();
                        self.state = Dsv41ParserState::InContent;
                    }
                    break;
                }
            }
        }
        out
    }

    fn coerce_dsml_param(
        &self,
        tool_name: &str,
        param_name: &str,
        string_attr: Option<bool>,
        raw_val: &str,
    ) -> Value {
        let clean_tool = tool_name.strip_prefix("tools.").unwrap_or(tool_name);
        let expected = self
            .explicit_types
            .get(clean_tool)
            .or_else(|| self.explicit_types.get(tool_name))
            .and_then(|m| m.get(param_name))
            .map(|s| s.as_str());

        match string_attr {
            Some(false) => {
                if expected == Some("string") {
                    self.schema.coerce(clean_tool, param_name, raw_val)
                } else {
                    try_parse_or_repair_json(raw_val.trim())
                        .unwrap_or_else(|| self.schema.coerce(clean_tool, param_name, raw_val))
                }
            }
            Some(true) => {
                if matches!(
                    expected,
                    Some("boolean" | "integer" | "number" | "object" | "array")
                ) {
                    self.schema.coerce(clean_tool, param_name, raw_val)
                } else {
                    Value::String(raw_val.to_owned())
                }
            }
            None => self.schema.coerce(clean_tool, param_name, raw_val),
        }
    }

    fn parse_tool_params(
        &mut self,
        tool_name: &str,
        mut cursor: &str,
    ) -> Option<Vec<(String, Value)>> {
        let mut pairs: Vec<(String, Value)> = Vec::new();
        while let Some((p_pos, p_tag)) = find_earliest_param_opener(cursor) {
            let after_p = &cursor[p_pos + p_tag.len()..];
            let Some(p_tag_end) = find_tag_end_respecting_quotes(after_p) else {
                self.had_truncated_tool_call = true;
                return None;
            };
            let p_attrs = &after_p[..p_tag_end];
            let p_attrs_trimmed = p_attrs.trim_start();
            let (param_name, string_attr, is_eq_syntax) =
                if let Some(eq_rest) = p_attrs_trimmed.strip_prefix('=') {
                    let pname = eq_rest
                        .trim()
                        .trim_matches(|c| c == '"' || c == '\'')
                        .to_owned();
                    (pname, None, true)
                } else {
                    let pname = parse_xml_attr(p_attrs, "name").unwrap_or_default();
                    let sattr = parse_xml_attr(p_attrs, "string").and_then(|s| match s.trim() {
                        "true" | "True" => Some(true),
                        "false" | "False" => Some(false),
                        _ => None,
                    });
                    (pname, sattr, false)
                };
            let val_begin = &after_p[p_tag_end + 1..];
            let Some((v_end, v_closer)) = find_earliest_of(val_begin, DSML_PARAM_CLOSERS) else {
                self.had_truncated_tool_call = true;
                return None;
            };
            let mut raw_val = &val_begin[..v_end];
            let rest = &val_begin[v_end + v_closer.len()..];
            if is_eq_syntax {
                raw_val = raw_val.strip_prefix('\n').unwrap_or(raw_val);
                raw_val = raw_val.strip_suffix('\n').unwrap_or(raw_val);
            }
            if !param_name.is_empty() {
                let val = self.coerce_dsml_param(tool_name, &param_name, string_attr, raw_val);
                pairs.push((param_name, val));
            }
            cursor = rest;
        }
        Some(pairs)
    }

    fn emit_parsed_tool_call(
        &mut self,
        name: String,
        pairs: &[(String, Value)],
    ) -> ParsedToolCall {
        let arguments = serialize_ordered_json_object(pairs);
        let index = self.tool_call_count;
        self.tool_call_count += 1;
        ParsedToolCall {
            index,
            id: format!("call_{}_{}", self.id_seed, index),
            name,
            arguments,
        }
    }

    fn build_tool_call_from_params(
        &mut self,
        tool_name: &str,
        body: &str,
    ) -> Option<ParsedToolCall> {
        let norm_name = self.schema.normalize_tool_name(tool_name);
        let pairs = self.parse_tool_params(&norm_name, body)?;
        Some(self.emit_parsed_tool_call(norm_name, &pairs))
    }

    fn parse_xml_or_json_tool_body(&mut self, raw: &str) -> Option<ParsedToolCall> {
        let trimmed = raw.trim();
        if let Some(fn_pos) = trimmed.find("<function=") {
            let after_fn = &trimmed[fn_pos + "<function=".len()..];
            let gt = find_tag_end_respecting_quotes(after_fn)?;
            let raw_name = after_fn[..gt]
                .trim()
                .trim_matches(|c| c == '"' || c == '\'');
            let name = self.schema.normalize_tool_name(raw_name);
            if name.is_empty() {
                return None;
            }
            let body = &after_fn[gt + 1..];
            let pairs = self.parse_tool_params(&name, body)?;
            return Some(self.emit_parsed_tool_call(name, &pairs));
        }
        if find_earliest_invoke_opener(trimmed).is_some() {
            return self.parse_dsml_invoke(trimmed);
        }
        let parsed = try_parse_or_repair_json(trimmed)?;
        let fn_obj = parsed.get("function").unwrap_or(&parsed);
        let raw_name = fn_obj.get("name").and_then(Value::as_str)?;
        let name = self.schema.normalize_tool_name(raw_name);
        if name.is_empty() {
            return None;
        }
        let args_val = fn_obj
            .get("arguments")
            .or_else(|| fn_obj.get("parameters"))
            .cloned()
            .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
        let arguments = match args_val {
            Value::String(s) => s,
            Value::Object(map) => {
                let pairs: Vec<(String, Value)> = map.into_iter().collect();
                serialize_ordered_json_object(&pairs)
            }
            other => other.to_string(),
        };
        let index = self.tool_call_count;
        self.tool_call_count += 1;
        Some(ParsedToolCall {
            index,
            id: format!("call_{}_{}", self.id_seed, index),
            name,
            arguments,
        })
    }

    fn parse_dsml_invoke(&mut self, block: &str) -> Option<ParsedToolCall> {
        if let Some((inv_pos, inv_tag)) = find_earliest_invoke_opener(block) {
            let after_opener = &block[inv_pos + inv_tag.len()..];
            let tag_end = find_tag_end_respecting_quotes(after_opener)?;
            let attrs = &after_opener[..tag_end];
            let raw_name = parse_xml_attr(attrs, "name")?;
            let name = self.schema.normalize_tool_name(&raw_name);
            if name.is_empty() {
                return None;
            }
            let cursor = &after_opener[tag_end + 1..];
            let pairs = self.parse_tool_params(&name, cursor)?;
            return Some(self.emit_parsed_tool_call(name, &pairs));
        }

        // Fallback A: `<function=NAME>` inside a `<｜DSML｜ calls>` / `<function_calls>` block.
        if block.contains("<function=") {
            return self.parse_xml_or_json_tool_body(block);
        }

        // Fallback B: `<tool_name><parameter ...>` directly inside a `<｜DSML｜ calls>` block.
        let trimmed = block.trim_start();
        if let Some((ident, tag_len)) = parse_leading_tool_ident_tag(trimmed)
            && !ident.eq_ignore_ascii_case("think")
        {
            let name = self.schema.normalize_tool_name(ident);
            if !name.is_empty() {
                let body = &trimmed[tag_len..];
                if find_earliest_param_opener(body).is_some()
                    || self.explicit_types.contains_key(name.as_str())
                {
                    let pairs = self.parse_tool_params(&name, body)?;
                    return Some(self.emit_parsed_tool_call(name, &pairs));
                }
            }
        }
        None
    }
}
