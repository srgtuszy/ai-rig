use crate::qwen_chat::{
    ParsedDelta, ParsedFullOutput, ParsedToolCall, ToolSchemaIndex, find_unquoted_end_think,
    is_think_quote_byte, parse_ordered_json_object_str, render_message_text,
    serialize_ordered_json_object,
};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct GlmPromptOptions {
    pub tools: Vec<Value>,
    pub enable_thinking: bool,
    pub reasoning_effort: String, // "low" | "high" | "max" (default "max")
    pub clear_thinking: bool,
}

impl Default for GlmPromptOptions {
    fn default() -> Self {
        Self {
            tools: Vec::new(),
            enable_thinking: true,
            reasoning_effort: "max".to_owned(),
            clear_thinking: false,
        }
    }
}

pub fn normalize_glm_effort(raw: Option<&str>) -> String {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low" | "minimal") => "low".to_owned(),
        Some("high" | "medium") => "high".to_owned(),
        _ => "max".to_owned(),
    }
}

pub fn extract_glm_options(req: &Value, has_grammar: bool) -> GlmPromptOptions {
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

    let raw_effort = req
        .get("reasoning_effort")
        .or_else(|| req.pointer("/reasoning/effort"))
        .or_else(|| req.pointer("/extra_body/reasoning_effort"))
        .or_else(|| req.pointer("/chat_template_kwargs/reasoning_effort"))
        .or_else(|| req.pointer("/extra_body/chat_template_kwargs/reasoning_effort"))
        .and_then(|v| v.as_str());

    let explicit_think = req
        .get("enable_thinking")
        .or_else(|| req.pointer("/chat_template_kwargs/enable_thinking"))
        .or_else(|| req.pointer("/extra_body/enable_thinking"))
        .or_else(|| req.pointer("/extra_body/chat_template_kwargs/enable_thinking"))
        .and_then(|v| v.as_bool());

    let explicit_zero_budget = req
        .get("thinking_budget_tokens")
        .or_else(|| req.get("thinking_budget"))
        .or_else(|| req.get("thinking_token_budget"))
        .or_else(|| req.get("reasoning_budget_tokens"))
        .or_else(|| req.pointer("/extra_body/thinking_budget_tokens"))
        .or_else(|| req.pointer("/extra_body/thinking_budget"))
        .and_then(|v| v.as_i64())
        == Some(0);

    let enable_thinking = if let Some(b) = explicit_think {
        b
    } else if raw_effort
        .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "none" | "off"))
        || has_grammar
        || explicit_zero_budget
    {
        false
    } else {
        true
    };

    let clear_thinking = req
        .get("clear_thinking")
        .or_else(|| req.pointer("/chat_template_kwargs/clear_thinking"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    GlmPromptOptions {
        tools,
        enable_thinking,
        reasoning_effort: normalize_glm_effort(raw_effort),
        clear_thinking,
    }
}

fn tool_to_glm_json(tool: &Value) -> Option<String> {
    let func = tool.get("function").unwrap_or(tool);
    if func.get("defer_loading").and_then(|v| v.as_bool()) == Some(true) {
        return None;
    }
    let Some(obj) = func.as_object() else {
        return Some(func.to_string());
    };
    let mut out = String::from("{");
    let mut first = true;
    for (k, v) in obj {
        if k == "defer_loading" || k == "strict" {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        if let Ok(ks) = serde_json::to_string(k) {
            out.push_str(&ks);
        }
        out.push_str(": ");
        if let Ok(vs) = serde_json::to_string(v) {
            out.push_str(&vs);
        }
    }
    out.push('}');
    Some(out)
}

fn id_of(obj: &Value) -> Option<&str> {
    obj.get("tool_call_id")
        .or_else(|| obj.get("id"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
}

fn render_glm5_tool_response(msg: &Value, out: &mut String) {
    let content = msg.get("content").unwrap_or(&Value::Null);
    if let Some(s) = content.as_str() {
        out.push_str("<tool_response>");
        out.push_str(s);
        out.push_str("</tool_response>");
        return;
    }
    if let Some(arr) = content.as_array()
        && arr
            .first()
            .is_some_and(|e| e.get("output").is_some())
    {
        for entry in arr {
            let txt = render_message_text(entry.get("output").unwrap_or(&Value::Null));
            out.push_str("<tool_response>");
            out.push_str(&txt);
            out.push_str("</tool_response>");
        }
        return;
    }
    let txt = render_message_text(content);
    out.push_str("<tool_response>");
    out.push_str(&txt);
    out.push_str("</tool_response>");
}

fn append_glm5_assistant_tool_call(tc: &Value, out: &mut String) {
    let func = tc.get("function").unwrap_or(tc);
    let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
    out.push_str("<tool_call>");
    out.push_str(name);
    if let Some(args) = func.get("arguments") {
        let mut emit_kv = |k: &str, v: &Value| {
            out.push_str("<arg_key>");
            out.push_str(k);
            out.push_str("</arg_key><arg_value>");
            match v {
                Value::String(s) => out.push_str(s),
                other => {
                    if let Ok(s) = serde_json::to_string(other) {
                        out.push_str(&s);
                    }
                }
            }
            out.push_str("</arg_value>");
        };
        match args {
            Value::String(raw) => {
                if let Some(pairs) = parse_ordered_json_object_str(raw) {
                    for (k, v) in &pairs {
                        emit_kv(k, v);
                    }
                } else if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw) {
                    for (k, v) in &map {
                        emit_kv(k, v);
                    }
                }
            }
            Value::Object(map) => {
                for (k, v) in map {
                    emit_kv(k, v);
                }
            }
            _ => {}
        }
    }
    out.push_str("</tool_call>");
}

fn append_glm5_messages_body(messages: &[Value], clear_thinking: bool, out: &mut String) {
    let last_user_index = messages
        .iter()
        .rposition(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"));

    let mut i = 0usize;
    while i < messages.len() {
        let m = &messages[i];
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "user" => {
                out.push_str("<|user|>");
                out.push_str(&render_message_text(m.get("content").unwrap_or(&Value::Null)));
                i += 1;
            }
            "system" | "developer" => {
                out.push_str("<|system|>");
                out.push_str(&render_message_text(m.get("content").unwrap_or(&Value::Null)));
                i += 1;
            }
            "assistant" => {
                out.push_str("<|assistant|>");
                let mut content = render_message_text(m.get("content").unwrap_or(&Value::Null));
                let mut reasoning: Option<String> = m
                    .get("reasoning_content")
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
                let keep_reasoning =
                    !clear_thinking || last_user_index.is_none_or(|lu| i > lu);
                if keep_reasoning && let Some(ref r) = reasoning {
                    out.push_str("<think>");
                    out.push_str(r);
                    out.push_str("</think>");
                } else {
                    out.push_str("<think></think>");
                }
                let trimmed = content.trim();
                if !trimmed.is_empty() {
                    out.push_str(trimmed);
                }
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        append_glm5_assistant_tool_call(tc, out);
                    }
                }
                i += 1;
            }
            "tool" => {
                let blk_start = i;
                let mut blk_end = i + 1;
                while blk_end < messages.len()
                    && messages[blk_end].get("role").and_then(|v| v.as_str()) == Some("tool")
                {
                    blk_end += 1;
                }
                out.push_str("<|observation|>");

                let prev_tcs = if blk_start > 0
                    && messages[blk_start - 1]
                        .get("role")
                        .and_then(|v| v.as_str())
                        == Some("assistant")
                {
                    messages[blk_start - 1]
                        .get("tool_calls")
                        .and_then(|v| v.as_array())
                } else {
                    None
                };

                let mut can_sort = false;
                if let Some(tcs) = prev_tcs
                    && !tcs.is_empty()
                {
                    let mut tc_ids: Vec<&str> = Vec::with_capacity(tcs.len());
                    let mut ok = true;
                    for tc in tcs {
                        if let Some(id) = id_of(tc)
                            && !tc_ids.contains(&id)
                        {
                            tc_ids.push(id);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let mut seen_res_ids: Vec<&str> = Vec::new();
                        for msg in &messages[blk_start..blk_end] {
                            if let Some(rid) = id_of(msg)
                                && !seen_res_ids.contains(&rid)
                                && tc_ids.contains(&rid)
                            {
                                seen_res_ids.push(rid);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    }
                    can_sort = ok;
                }

                if can_sort && let Some(tcs) = prev_tcs {
                    for tc in tcs {
                        if let Some(tc_id) = id_of(tc) {
                            for msg in &messages[blk_start..blk_end] {
                                if id_of(msg) == Some(tc_id) {
                                    render_glm5_tool_response(msg, out);
                                }
                            }
                        }
                    }
                } else {
                    for msg in &messages[blk_start..blk_end] {
                        render_glm5_tool_response(msg, out);
                    }
                }
                i = blk_end;
            }
            _ => {
                i += 1;
            }
        }
    }
}

pub fn append_glm5_generation_prompt(out: &mut String, enable_thinking: bool) {
    if enable_thinking {
        out.push_str("<|assistant|><think>");
    } else {
        out.push_str("<|assistant|><think></think>");
    }
}

/// Exact Rust implementation of the `GLM-5.3-Flash` GGUF `tokenizer.chat_template`.
pub fn format_glm5_prompt(
    messages: &[Value],
    opts: &GlmPromptOptions,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::with_capacity(4096);
    let effort_label = match opts.reasoning_effort.as_str() {
        "low" => "Low",
        "high" => "High",
        _ => "Max",
    };
    out.push_str("[gMASK]<sop><|system|>Reasoning Effort: ");
    out.push_str(effort_label);

    if !opts.tools.is_empty() {
        let mut rendered_tools = Vec::new();
        for t in &opts.tools {
            if let Some(s) = tool_to_glm_json(t) {
                rendered_tools.push(s);
            }
        }
        if !rendered_tools.is_empty() {
            out.push_str(
                "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            );
            for s in rendered_tools {
                out.push_str(&s);
                out.push('\n');
            }
            out.push_str(
                "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>",
            );
        }
    }

    append_glm5_messages_body(messages, opts.clear_thinking, &mut out);

    if add_generation_prompt {
        append_glm5_generation_prompt(&mut out, opts.enable_thinking);
    }
    out
}

/// Format only the new tail messages + generation prompt for CoW-forked child workers.
pub fn format_glm5_fork_delta(
    messages: &[Value],
    opts: &GlmPromptOptions,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::with_capacity(1024);
    append_glm5_messages_body(messages, opts.clear_thinking, &mut out);
    if add_generation_prompt {
        append_glm5_generation_prompt(&mut out, opts.enable_thinking);
    }
    out
}

/// Format new tail messages after `prev_assistant` for GLM-5 transcript delta caching,
/// preserving `tool_call_id` ordering when `tail_messages` starts with parallel tool results.
pub fn format_glm5_tail_messages(
    prev_assistant: Option<&Value>,
    tail_messages: &[Value],
    opts: &GlmPromptOptions,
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
        let mut prefix_only = String::with_capacity(256);
        append_glm5_messages_body(std::slice::from_ref(prev), false, &mut prefix_only);
        let mut combined = Vec::with_capacity(1 + tail_messages.len());
        combined.push(prev.clone());
        combined.extend_from_slice(tail_messages);
        let mut full = String::with_capacity(prefix_only.len() + 1024);
        append_glm5_messages_body(&combined, opts.clear_thinking, &mut full);
        let mut out = if let Some(stripped) = full.strip_prefix(&prefix_only) {
            stripped.to_owned()
        } else {
            let mut fallback = String::with_capacity(1024);
            append_glm5_messages_body(tail_messages, opts.clear_thinking, &mut fallback);
            fallback
        };
        if add_generation_prompt {
            append_glm5_generation_prompt(&mut out, opts.enable_thinking);
        }
        return out;
    }
    format_glm5_fork_delta(tail_messages, opts, add_generation_prompt)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GlmParserState {
    InThink,
    InContent,
    InToolCall,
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

pub struct GlmStreamParser {
    state: GlmParserState,
    buf: String,
    last_think_byte: Option<u8>,
    pending_ws: String,
    saw_content: bool,
    schema: ToolSchemaIndex,
    id_seed: u64,
    tool_call_count: usize,
    had_truncated_tool_call: bool,
}

impl GlmStreamParser {
    pub fn new(prompt_opens_think: bool, tools: &[Value], id_seed: u64) -> Self {
        Self {
            state: if prompt_opens_think {
                GlmParserState::InThink
            } else {
                GlmParserState::InContent
            },
            buf: String::new(),
            last_think_byte: None,
            pending_ws: String::new(),
            saw_content: false,
            schema: ToolSchemaIndex::from_tools(tools),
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

    fn drain_ready(&mut self, eof: bool) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        loop {
            match self.state {
                GlmParserState::InThink => {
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
                        self.state = GlmParserState::InContent;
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
                GlmParserState::InContent => {
                    if let Some(idx) = self.buf.find("<tool_call>") {
                        let before = self.buf[..idx].to_owned();
                        self.emit_content_segment(&before, true, &mut out);
                        self.buf.drain(..idx + "<tool_call>".len());
                        self.state = GlmParserState::InToolCall;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        holdback_prefix_len(&self.buf, &["<tool_call>"])
                    };
                    let safe_len = self.buf.len() - keep;
                    if safe_len > 0 {
                        let seg = self.buf[..safe_len].to_owned();
                        self.buf.drain(..safe_len);
                        self.emit_content_segment(&seg, eof, &mut out);
                    } else if eof {
                        self.pending_ws.clear();
                    }
                    break;
                }
                GlmParserState::InToolCall => {
                    if let Some(idx) = self.buf.find("</tool_call>") {
                        let body = self.buf[..idx].to_owned();
                        self.buf.drain(..idx + "</tool_call>".len());
                        if let Some(tc) = self.parse_glm_tool_call(&body) {
                            out.push(ParsedDelta::ToolCall(tc));
                        }
                        self.pending_ws.clear();
                        self.state = GlmParserState::InContent;
                        continue;
                    }
                    if eof && !self.buf.is_empty() {
                        let body = std::mem::take(&mut self.buf);
                        if !body.trim().is_empty() {
                            self.had_truncated_tool_call = true;
                        }
                        self.state = GlmParserState::InContent;
                    }
                    break;
                }
            }
        }
        out
    }

    fn parse_glm_tool_call(&mut self, body: &str) -> Option<ParsedToolCall> {
        let trimmed = body.trim();
        if trimmed.is_empty() {
            return None;
        }

        // 1. Primary GLM-5 XML format:
        // `{function-name}<arg_key>{k1}</arg_key><arg_value>{v1}</arg_value>...`
        if let Some(first_key_idx) = trimmed.find("<arg_key>") {
            let name = trimmed[..first_key_idx].trim().to_owned();
            if name.is_empty() {
                return None;
            }
            let mut pairs: Vec<(String, Value)> = Vec::new();
            let mut cursor = &trimmed[first_key_idx..];
            while let Some(k_start) = cursor.find("<arg_key>") {
                let after_k = &cursor[k_start + "<arg_key>".len()..];
                let Some(k_end) = after_k.find("</arg_key>") else {
                    break;
                };
                let arg_key = after_k[..k_end].trim().to_owned();
                let after_k_tag = &after_k[k_end + "</arg_key>".len()..];
                let Some(v_start) = after_k_tag.find("<arg_value>") else {
                    break;
                };
                let val_begin = &after_k_tag[v_start + "<arg_value>".len()..];
                let (raw_val, rest) = match val_begin.find("</arg_value>") {
                    Some(v_end) => (
                        &val_begin[..v_end],
                        &val_begin[v_end + "</arg_value>".len()..],
                    ),
                    None => (val_begin, ""),
                };
                let val_clean =
                    if raw_val.starts_with('\n') && raw_val.ends_with('\n') && raw_val.len() >= 2 {
                        &raw_val[1..raw_val.len() - 1]
                    } else {
                        raw_val
                    };
                let coerced = self.schema.coerce(&name, &arg_key, val_clean);
                pairs.push((arg_key, coerced));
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

        // 2. Fallback JSON format: `{"name": "...", "arguments": ...}`
        if trimmed.starts_with('{')
            && let Ok(v) = serde_json::from_str::<Value>(trimmed)
            && let Some(name) = v.get("name").and_then(|n| n.as_str())
        {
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
                name: name.to_owned(),
                arguments,
            });
        }

        // 3. Zero-arg function invocation: `<tool_call>list_tools</tool_call>`
        if !trimmed.contains('<') && !trimmed.contains('{') {
            let index = self.tool_call_count;
            self.tool_call_count += 1;
            return Some(ParsedToolCall {
                index,
                id: format!("call_{}_{}", self.id_seed, index),
                name: trimmed.to_owned(),
                arguments: "{}".to_owned(),
            });
        }

        None
    }
}
