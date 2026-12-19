use crate::gguf::{GgufError, GgufModelSet};
use ahash::AHashMap;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub struct BpeTokenizer {
    vocab: Vec<String>,
    token_to_id: AHashMap<String, u32>,
    merges: AHashMap<(u32, u32), (usize, u32)>,
    special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: AHashMap<char, u8>,
    max_digits: usize,
    include_marks: bool,
    is_joyai: bool,
    pub eos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub bos_token_id: u32,
    pub pad_token_id: u32,
}

impl BpeTokenizer {
    pub fn from_gguf(gguf: &GgufModelSet) -> Result<Self, GgufError> {
        let tokens_val = gguf.req_meta("tokenizer.ggml.tokens")?;
        let raw_tokens = tokens_val
            .as_str_vec()
            .ok_or_else(|| GgufError::MissingMeta("tokenizer.ggml.tokens".into()))?;
        let vocab: Vec<String> = raw_tokens.into_iter().map(|s| s.to_owned()).collect();

        let mut token_to_id = AHashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }

        let token_types = gguf
            .meta("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32_vec())
            .unwrap_or_default();

        // Collect CONTROL (3) and USER_DEFINED (4) tokens, sorted longest-first for greedy matching.
        let mut special_tokens = Vec::new();
        for (idx, tok) in vocab.iter().enumerate() {
            let tt = token_types.get(idx).copied().unwrap_or(1);
            if tt == 3 || tt == 4 {
                special_tokens.push((tok.clone(), idx as u32));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = AHashMap::new();
        if let Some(m_val) = gguf.meta("tokenizer.ggml.merges")
            && let Some(m_list) = m_val.as_str_vec()
        {
            merges.reserve(m_list.len());
            for (rank, entry) in m_list.into_iter().enumerate() {
                if let Some((a, b)) = entry.split_once(' ')
                    && let (Some(&id_a), Some(&id_b)) = (token_to_id.get(a), token_to_id.get(b))
                {
                    let mut combined = String::with_capacity(a.len() + b.len());
                    combined.push_str(a);
                    combined.push_str(b);
                    if let Some(&merged_id) = token_to_id.get(&combined) {
                        merges.insert((id_a, id_b), (rank, merged_id));
                    }
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        let pre = gguf
            .meta("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen35");
        let is_glm = matches!(pre, "glm4" | "glm5");
        let is_joyai = matches!(pre, "joyai-llm" | "hy-v4");
        let max_digits = if is_glm { 3 } else { 1 };
        let include_marks = !is_glm;

        let eos_token_id = gguf
            .meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(248046);
        let bos_token_id = gguf
            .meta("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(248044);
        let pad_token_id = gguf
            .meta("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(eos_token_id);

        let mut eos_token_ids = vec![eos_token_id];
        for tok_str in [
            "<|endoftext|>",
            "<|im_end|>",
            "<|user|>",
            "<|observation|>",
            "<eop>",
            "<｜end▁of▁sentence｜>",
        ] {
            if let Some(&id) = token_to_id.get(tok_str)
                && !eos_token_ids.contains(&id)
            {
                eos_token_ids.push(id);
            }
        }

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
            max_digits,
            include_marks,
            is_joyai,
            eos_token_id,
            eos_token_ids,
            bos_token_id,
            pad_token_id,
        })
    }

    #[inline]
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_token_ids.contains(&id)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.vocab.get(id as usize).map(|s| s.as_str())
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.token_to_id.get(s).copied()
    }

    pub fn byte_to_char_map(&self) -> &[char; 256] {
        &self.byte_to_char
    }

    pub fn special_token_ids(&self) -> Vec<u32> {
        self.special_tokens.iter().map(|&(_, id)| id).collect()
    }

    /// Encode text with greedy special-token matching (`allow_special = true`) and Qwen35 pre-tokenization.
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if !allow_special || self.special_tokens.is_empty() {
            self.encode_plain(text, &mut out);
            return out;
        }

        let mut pos = 0usize;
        let mut plain_start = 0usize;
        while pos < text.len() {
            let rem = &text[pos..];
            if let Some(&(ref sp, sid)) = self
                .special_tokens
                .iter()
                .find(|(sp, _)| rem.starts_with(sp.as_str()))
            {
                if plain_start < pos {
                    self.encode_plain(&text[plain_start..pos], &mut out);
                }
                out.push(sid);
                pos += sp.len();
                plain_start = pos;
            } else {
                let ch = rem.chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let mut bpe_buf = String::with_capacity(64);
        let mut work: Vec<u32> = Vec::with_capacity(64);
        if self.is_joyai {
            for_each_joyai_chunk(text, |chunk| {
                self.encode_chunk(chunk, &mut bpe_buf, &mut work, out);
            });
        } else {
            for chunk in PreChunks::new(text, self.max_digits, self.include_marks) {
                self.encode_chunk(chunk, &mut bpe_buf, &mut work, out);
            }
        }
    }

    fn encode_chunk(
        &self,
        chunk: &str,
        bpe_buf: &mut String,
        work: &mut Vec<u32>,
        out: &mut Vec<u32>,
    ) {
        bpe_buf.clear();
        for &b in chunk.as_bytes() {
            bpe_buf.push(self.byte_to_char[b as usize]);
        }
        if let Some(&id) = self.token_to_id.get(bpe_buf) {
            out.push(id);
            return;
        }
        work.clear();
        for ch in bpe_buf.chars() {
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp);
            if let Some(&id) = self.token_to_id.get(s) {
                work.push(id);
            }
        }
        while work.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..work.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&(work[i], work[i + 1]))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = i;
                    best_merged = merged;
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            work[best_idx] = best_merged;
            work.remove(best_idx + 1);
        }
        out.extend_from_slice(work);
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.vocab.get(id as usize) else {
            return Vec::new();
        };
        if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
            return Vec::new();
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        bytes
    }

    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let Some(tok) = self.vocab.get(id as usize) else {
                continue;
            };
            if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
                if !skip_special {
                    bytes.extend_from_slice(tok.as_bytes());
                }
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
        }
        bytes
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_special)).into_owned()
    }

    pub fn format_chat_prompt(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> String {
        let mut s = String::new();
        for msg in messages {
            s.push_str("<|im_start|>");
            s.push_str(&msg.role);
            s.push('\n');
            s.push_str(&msg.content);
            s.push_str("<|im_end|>\n");
        }
        if add_generation_prompt {
            s.push_str("<|im_start|>assistant\n");
        }
        s
    }

    /// Format chat turns using DeepSeek-V4.1-Flash's exact `joyai-llm` / `encoding.py` template.
    pub fn format_deepseek41_chat_prompt(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: bool,
        reasoning_budget: u32,
    ) -> String {
        format_deepseek41_chat_prompt(
            messages,
            add_generation_prompt,
            enable_thinking,
            reasoning_budget,
        )
    }
}

/// Format chat turns using DeepSeek-V4.1-Flash's exact `joyai-llm` / `encoding.py` template.
pub fn format_deepseek41_chat_prompt(
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    enable_thinking: bool,
    reasoning_budget: u32,
) -> String {
    let budget = reasoning_budget.clamp(1, 100);
    // Merge consecutive `user` turns with `\n\n` matching the GGUF chat template.
    let mut merged: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    for m in messages {
        if m.role == "user"
            && let Some(prev) = merged.last_mut()
            && prev.role == "user"
        {
            if !prev.content.is_empty() && !m.content.is_empty() {
                prev.content.push_str("\n\n");
            }
            prev.content.push_str(&m.content);
            continue;
        }
        merged.push(m.clone());
    }

    let mut last_user: Option<usize> = None;
    for (idx, m) in merged.iter().enumerate() {
        if m.role == "user" || (m.role == "system" && idx > 0) {
            last_user = Some(idx);
        }
    }

    let mut s = String::from("<｜begin▁of▁sentence｜>");
    if merged.is_empty() {
        if enable_thinking {
            s.push_str("<｜System｜>");
            s.push_str(&format!(
                "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            ));
        }
        return s;
    }

    let n = merged.len();
    for (idx, m) in merged.iter().enumerate() {
        if idx == 0 {
            if enable_thinking || m.role == "system" {
                s.push_str("<｜System｜>");
            }
            if enable_thinking {
                s.push_str(&format!(
                    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                ));
            }
        }

        match m.role.as_str() {
            "system" => {
                if idx > 0 {
                    s.push_str("<｜System｜>");
                }
                s.push_str(&m.content);
            }
            "user" => {
                s.push_str("<｜User｜>");
                s.push_str(&m.content);
            }
            "assistant" => {
                s.push_str(&m.content);
                s.push_str("<｜end▁of▁sentence｜>");
            }
            other => {
                s.push_str("<｜");
                s.push_str(other);
                s.push_str("｜>");
                s.push_str(&m.content);
            }
        }

        let is_last = idx + 1 == n;
        let next_is_assistant = !is_last && merged[idx + 1].role == "assistant";
        if (is_last || next_is_assistant)
            && (m.role == "user" || (m.role == "system" && idx > 0))
            && (add_generation_prompt || !is_last)
        {
            s.push_str("<｜Assistant｜>");
            if enable_thinking && last_user.is_none_or(|lu| idx >= lu) {
                s.push_str("<think>");
            } else {
                s.push_str("</think>");
            }
        }
    }
    s
}

fn build_gpt2_byte_maps() -> ([char; 256], AHashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = AHashMap::with_capacity(256);
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }
    let mut next_cp = 256u32;
    for b in 0u16..=255 {
        let ch = if is_direct[b as usize] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(next_cp).unwrap();
            next_cp += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
    )
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_letter_or_mark(c: char) -> bool {
    is_letter(c) || is_combining_mark(c)
}

/// Exact Qwen35 (`max_digits=1, include_marks=true`) and ChatGLM4/GLM5 (`max_digits=3, include_marks=false`)
/// pre-tokenizer chunker without external regex runtime dependencies.
struct PreChunks<'a> {
    rest: &'a str,
    max_digits: usize,
    include_marks: bool,
}

impl<'a> PreChunks<'a> {
    fn new(s: &'a str, max_digits: usize, include_marks: bool) -> Self {
        Self {
            rest: s,
            max_digits,
            include_marks,
        }
    }

    #[inline]
    fn is_word_char(&self, c: char) -> bool {
        if self.include_marks {
            is_letter_or_mark(c)
        } else {
            is_letter(c)
        }
    }
}

impl<'a> Iterator for PreChunks<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let s = self.rest;
        let bytes = s.as_bytes();

        // 1. Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if bytes[0] == b'\'' && bytes.len() >= 2 {
            let b1 = bytes[1].to_ascii_lowercase();
            if matches!(b1, b's' | b't' | b'm' | b'd') {
                let (chunk, tail) = s.split_at(2);
                self.rest = tail;
                return Some(chunk);
            }
            if bytes.len() >= 3 {
                let b2 = bytes[2].to_ascii_lowercase();
                if (b1 == b'r' && b2 == b'e')
                    || (b1 == b'v' && b2 == b'e')
                    || (b1 == b'l' && b2 == b'l')
                {
                    let (chunk, tail) = s.split_at(3);
                    self.rest = tail;
                    return Some(chunk);
                }
            }
        }

        let mut chars = s.char_indices();
        let (_, c0) = chars.next().unwrap();

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}(\p{M})]+
        if self.is_word_char(c0) {
            let mut end = c0.len_utf8();
            for (idx, ch) in chars {
                if self.is_word_char(ch) {
                    end = idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            let (chunk, tail) = s.split_at(end);
            self.rest = tail;
            return Some(chunk);
        }
        if c0 != '\r' && c0 != '\n' && !is_letter(c0) && !c0.is_numeric() {
            if let Some((idx1, c1)) = chars.next()
                && self.is_word_char(c1)
            {
                let mut end = idx1 + c1.len_utf8();
                for (idx, ch) in chars {
                    if self.is_word_char(ch) {
                        end = idx + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                let (chunk, tail) = s.split_at(end);
                self.rest = tail;
                return Some(chunk);
            }
        }

        // 3. \p{N}{1,max_digits}
        if c0.is_numeric() {
            let mut end = c0.len_utf8();
            if self.max_digits > 1 {
                let mut count = 1usize;
                for (idx, ch) in chars {
                    if count < self.max_digits && ch.is_numeric() {
                        end = idx + ch.len_utf8();
                        count += 1;
                    } else {
                        break;
                    }
                }
            }
            let (chunk, tail) = s.split_at(end);
            self.rest = tail;
            return Some(chunk);
        }

        // 4.  ?[^\s\p{L}(\p{M})\p{N}]+[\r\n]*
        let mut sym_start = None;
        if !c0.is_whitespace() && !self.is_word_char(c0) && !c0.is_numeric() {
            sym_start = Some(0usize);
        } else if c0 == ' ' {
            let mut after_sp = s[1..].chars();
            if let Some(c1) = after_sp.next()
                && !c1.is_whitespace()
                && !self.is_word_char(c1)
                && !c1.is_numeric()
            {
                sym_start = Some(1usize);
            }
        }
        if let Some(off) = sym_start {
            let mut end = off;
            for (idx, ch) in s[off..].char_indices() {
                if !ch.is_whitespace() && !self.is_word_char(ch) && !ch.is_numeric() {
                    end = off + idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            while end < s.len() && matches!(bytes[end], b'\r' | b'\n') {
                end += 1;
            }
            let (chunk, tail) = s.split_at(end);
            self.rest = tail;
            return Some(chunk);
        }

        // 5. Whitespace alternatives: \s*[\r\n]+ | \s+(?!\S) | \s+
        if c0.is_whitespace() {
            let mut ws_end = 0usize;
            let mut last_nl_end = None;
            for (idx, ch) in s.char_indices() {
                if ch.is_whitespace() {
                    ws_end = idx + ch.len_utf8();
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(ws_end);
                    }
                } else {
                    break;
                }
            }
            if let Some(nl_end) = last_nl_end {
                let (chunk, tail) = s.split_at(nl_end);
                self.rest = tail;
                return Some(chunk);
            }
            let cut = whitespace_non_nl_cut(s, ws_end);
            let (chunk, tail) = s.split_at(cut);
            self.rest = tail;
            return Some(chunk);
        }

        // Fallback single char
        let (chunk, tail) = s.split_at(c0.len_utf8());
        self.rest = tail;
        Some(chunk)
    }
}

#[inline]
fn whitespace_non_nl_cut(s: &str, ws_end: usize) -> usize {
    if ws_end < s.len() {
        let mut prev_start = 0usize;
        for (idx, _) in s[..ws_end].char_indices() {
            prev_start = idx;
        }
        if prev_start > 0 { prev_start } else { ws_end }
    } else {
        ws_end
    }
}

#[inline]
fn is_ascii_punct(c: char) -> bool {
    c.is_ascii()
        && matches!(
            c as u8,
            b'!'..=b'/' | b':'..=b'@' | b'['..=b'`' | b'{'..=b'~'
        )
}

#[inline]
fn is_punct_or_symbol(c: char) -> bool {
    is_ascii_punct(c)
        || (!c.is_ascii()
            && !c.is_whitespace()
            && !c.is_control()
            && !is_letter_or_mark(c)
            && !c.is_numeric())
}

#[inline]
fn is_joyai_cjk(c: char) -> bool {
    matches!(
        c,
        '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}'
    )
}

/// Three-pass `joyai-llm` pre-tokenizer matching `llama.cpp` `LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM`:
/// 1) `\p{N}{1,3}`
/// 2) `[\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF]+`
/// 3) `[ascii_punct][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+`
fn for_each_joyai_chunk<'a>(text: &'a str, mut emit: impl FnMut(&'a str)) {
    let mut non_num_start = 0usize;
    let mut iter = text.char_indices().peekable();
    while let Some(&(i, c)) = iter.peek() {
        if c.is_numeric() {
            if non_num_start < i {
                for_each_joyai_cjk_split(&text[non_num_start..i], &mut emit);
            }
            // Emit consecutive digits in chunks of up to 3 chars (\p{N}{1,3}).
            let mut chunk_start = i;
            let mut count = 0usize;
            while let Some(&(j, dc)) = iter.peek() {
                if !dc.is_numeric() {
                    break;
                }
                iter.next();
                count += 1;
                let next_pos = j + dc.len_utf8();
                if count == 3 {
                    emit(&text[chunk_start..next_pos]);
                    chunk_start = next_pos;
                    count = 0;
                }
                non_num_start = next_pos;
            }
            if count > 0 {
                emit(&text[chunk_start..non_num_start]);
            }
        } else {
            iter.next();
        }
    }
    if non_num_start < text.len() {
        for_each_joyai_cjk_split(&text[non_num_start..], &mut emit);
    }
}

fn for_each_joyai_cjk_split<'a>(text: &'a str, emit: &mut impl FnMut(&'a str)) {
    let mut non_cjk_start = 0usize;
    let mut iter = text.char_indices().peekable();
    while let Some(&(i, c)) = iter.peek() {
        if is_joyai_cjk(c) {
            if non_cjk_start < i {
                for chunk in JoyaiTailChunks::new(&text[non_cjk_start..i]) {
                    emit(chunk);
                }
            }
            let run_start = i;
            let mut run_end = i;
            while let Some(&(j, cc)) = iter.peek() {
                if !is_joyai_cjk(cc) {
                    break;
                }
                iter.next();
                run_end = j + cc.len_utf8();
            }
            emit(&text[run_start..run_end]);
            non_cjk_start = run_end;
        } else {
            iter.next();
        }
    }
    if non_cjk_start < text.len() {
        for chunk in JoyaiTailChunks::new(&text[non_cjk_start..]) {
            emit(chunk);
        }
    }
}

#[inline]
fn take_while_len(s: &str, mut pred: impl FnMut(char) -> bool) -> usize {
    let mut end = 0usize;
    for (idx, ch) in s.char_indices() {
        if pred(ch) {
            end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

struct JoyaiTailChunks<'a> {
    rest: &'a str,
}

impl<'a> JoyaiTailChunks<'a> {
    fn new(rest: &'a str) -> Self {
        Self { rest }
    }
}

impl<'a> Iterator for JoyaiTailChunks<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let s = self.rest;
        let bytes = s.as_bytes();
        let mut chars = s.char_indices();
        let (_, c0) = chars.next().unwrap();

        // 1. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
        if is_ascii_punct(c0) {
            let off1 = c0.len_utf8();
            if let Some(c1) = s[off1..].chars().next()
                && c1.is_ascii_alphabetic()
            {
                let end = off1 + take_while_len(&s[off1..], |ch| ch.is_ascii_alphabetic());
                let (chunk, tail) = s.split_at(end);
                self.rest = tail;
                return Some(chunk);
            }
        }

        // 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        if is_letter_or_mark(c0) {
            let end = take_while_len(s, is_letter_or_mark);
            let (chunk, tail) = s.split_at(end);
            self.rest = tail;
            return Some(chunk);
        }
        if c0 != '\r' && c0 != '\n' && !is_letter(c0) && !is_punct_or_symbol(c0) {
            let off1 = c0.len_utf8();
            if let Some(c1) = s[off1..].chars().next()
                && is_letter_or_mark(c1)
            {
                let end = off1 + take_while_len(&s[off1..], is_letter_or_mark);
                let (chunk, tail) = s.split_at(end);
                self.rest = tail;
                return Some(chunk);
            }
        }

        // 3.  ?[\p{P}\p{S}]+[\r\n]*
        let mut sym_start = None;
        if is_punct_or_symbol(c0) {
            sym_start = Some(0usize);
        } else if c0 == ' '
            && let Some(c1) = s[1..].chars().next()
            && is_punct_or_symbol(c1)
        {
            sym_start = Some(1usize);
        }
        if let Some(off) = sym_start {
            let mut end = off + take_while_len(&s[off..], is_punct_or_symbol);
            while end < s.len() && matches!(bytes[end], b'\r' | b'\n') {
                end += 1;
            }
            let (chunk, tail) = s.split_at(end);
            self.rest = tail;
            return Some(chunk);
        }

        // 4. \s*[\r\n]+ | \s+(?!\S) | \s+
        if c0.is_whitespace() {
            let mut ws_end = 0usize;
            let mut last_nl_end = None;
            for (idx, ch) in s.char_indices() {
                if ch.is_whitespace() {
                    ws_end = idx + ch.len_utf8();
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(ws_end);
                    }
                } else {
                    break;
                }
            }
            if let Some(nl_end) = last_nl_end {
                let (chunk, tail) = s.split_at(nl_end);
                self.rest = tail;
                return Some(chunk);
            }
            let cut = whitespace_non_nl_cut(s, ws_end);
            let (chunk, tail) = s.split_at(cut);
            self.rest = tail;
            return Some(chunk);
        }

        let (chunk, tail) = s.split_at(c0.len_utf8());
        self.rest = tail;
        Some(chunk)
    }
}
