use crate::gguf::{GgufError, GgufModelSet};
use ahash::AHashMap;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const PARALLEL_ENCODE_MIN_BYTES: usize = 32 * 1024;
const PARALLEL_ENCODE_MAX_WORKERS: usize = 6;
const HEAP_MERGE_THRESHOLD: usize = 24;
const MISS_CACHE_SLOTS: usize = 2048;
const MISS_CACHE_MASK: usize = MISS_CACHE_SLOTS - 1;
const MISS_CACHE_MAX_KEY: usize = 48;
const MISS_CACHE_MAX_TOKS: usize = 12;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[inline]
const fn pack_pair(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | (b as u64)
}

#[inline]
const fn pack_rank_id(rank: u32, id: u32) -> u64 {
    ((rank as u64) << 32) | (id as u64)
}

#[inline]
const fn unpack_rank_id(v: u64) -> (u32, u32) {
    ((v >> 32) as u32, v as u32)
}

#[inline]
const fn utf8_char_width(b0: u8) -> usize {
    if b0 < 0x80 {
        1
    } else if b0 < 0xE0 {
        2
    } else if b0 < 0xF0 {
        3
    } else {
        4
    }
}

#[inline]
const fn is_ascii_punct_byte(b: u8) -> bool {
    matches!(b, b'!'..=b'/' | b':'..=b'@' | b'['..=b'`' | b'{'..=b'~')
}

#[derive(Clone, Copy)]
struct MissCacheSlot {
    hash: u64,
    key_len: u8,
    val_len: u8,
    key: [u8; MISS_CACHE_MAX_KEY],
    vals: [u32; MISS_CACHE_MAX_TOKS],
}

impl Default for MissCacheSlot {
    #[inline]
    fn default() -> Self {
        Self {
            hash: 0,
            key_len: 0,
            val_len: 0,
            key: [0u8; MISS_CACHE_MAX_KEY],
            vals: [0u32; MISS_CACHE_MAX_TOKS],
        }
    }
}

struct PieceMissCache {
    slots: Vec<MissCacheSlot>,
}

impl PieceMissCache {
    #[inline]
    fn new() -> Self {
        Self {
            slots: vec![MissCacheSlot::default(); MISS_CACHE_SLOTS],
        }
    }

    #[inline]
    fn hash_bytes(bytes: &[u8]) -> u64 {
        let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ ((bytes.len() as u64) << 32);
        let mut i = 0usize;
        while i + 8 <= bytes.len() {
            let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            h = (h ^ w).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            i += 8;
        }
        if i < bytes.len() {
            let mut tail = 0u64;
            let mut sh = 0;
            while i < bytes.len() {
                tail |= (bytes[i] as u64) << sh;
                sh += 8;
                i += 1;
            }
            h = (h ^ tail).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
        h ^ (h >> 31)
    }

    #[inline]
    fn lookup(&self, bytes: &[u8], hash: u64) -> Option<&[u32]> {
        let slot = &self.slots[(hash as usize) & MISS_CACHE_MASK];
        let klen = bytes.len();
        if slot.key_len as usize == klen && slot.hash == hash && &slot.key[..klen] == bytes {
            Some(&slot.vals[..slot.val_len as usize])
        } else {
            None
        }
    }

    #[inline]
    fn insert(&mut self, bytes: &[u8], hash: u64, toks: &[u32]) {
        let klen = bytes.len();
        let vlen = toks.len();
        if klen == 0 || klen > MISS_CACHE_MAX_KEY || vlen == 0 || vlen > MISS_CACHE_MAX_TOKS {
            return;
        }
        let slot = &mut self.slots[(hash as usize) & MISS_CACHE_MASK];
        slot.hash = hash;
        slot.key_len = klen as u8;
        slot.val_len = vlen as u8;
        slot.key[..klen].copy_from_slice(bytes);
        slot.vals[..vlen].copy_from_slice(toks);
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct MergeCand {
    rank: u32,
    left: u32,
    right: u32,
    left_tok: u32,
    right_tok: u32,
    merged: u32,
}

impl Ord for MergeCand {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by `(rank, left)` matching greedy leftmost tie-breaking.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for MergeCand {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct MergeNode {
    tok: u32,
    prev: u32,
    next: u32,
    alive: bool,
}

#[derive(Default)]
struct BpeWorkScratch {
    work: Vec<u32>,
    nodes: Vec<MergeNode>,
    heap: BinaryHeap<MergeCand>,
    miss_cache: Option<PieceMissCache>,
}

impl BpeWorkScratch {
    fn new(use_cache: bool) -> Self {
        Self {
            work: Vec::with_capacity(64),
            nodes: Vec::new(),
            heap: BinaryHeap::new(),
            miss_cache: use_cache.then(PieceMissCache::new),
        }
    }
}

#[derive(Clone)]
pub struct BpeTokenizer {
    vocab: Vec<String>,
    token_to_id: AHashMap<String, u32>,
    raw_token_to_id: AHashMap<Box<[u8]>, u32>,
    byte_token_ids: [u32; 256],
    merges: AHashMap<u64, u64>,
    special_tokens: Vec<(String, u32)>,
    special_first_byte: [bool; 256],
    special_buckets: Box<[Vec<usize>; 256]>,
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
            if (tt == 3 || tt == 4) && !tok.is_empty() {
                special_tokens.push((tok.clone(), idx as u32));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut special_first_byte = [false; 256];
        let mut special_buckets: Box<[Vec<usize>; 256]> =
            Box::new(std::array::from_fn(|_| Vec::new()));
        for (sp_idx, (sp, _)) in special_tokens.iter().enumerate() {
            let b0 = sp.as_bytes()[0] as usize;
            special_first_byte[b0] = true;
            special_buckets[b0].push(sp_idx);
        }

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
                        merges.insert(
                            pack_pair(id_a, id_b),
                            pack_rank_id(rank as u32, merged_id),
                        );
                    }
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let (raw_token_to_id, byte_token_ids) =
            build_raw_vocab_tables(&vocab, &token_to_id, &byte_to_char, &char_to_byte);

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
            raw_token_to_id,
            byte_token_ids,
            merges,
            special_tokens,
            special_first_byte,
            special_buckets,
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

    /// Encode text with greedy special-token matching (`allow_special = true`) and Qwen35/GLM/JoyAI pre-tokenization.
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if !allow_special || self.special_tokens.is_empty() {
            self.encode_plain(text, &mut out);
            return out;
        }

        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        while pos < bytes.len() {
            let b0 = bytes[pos];
            if !self.special_first_byte[b0 as usize] {
                if b0 < 0x80 {
                    pos += 1;
                    while pos < bytes.len() {
                        let bn = bytes[pos];
                        if bn >= 0x80 || self.special_first_byte[bn as usize] {
                            break;
                        }
                        pos += 1;
                    }
                } else {
                    pos += utf8_char_width(b0);
                }
                continue;
            }

            let rem = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            for &sp_idx in &self.special_buckets[b0 as usize] {
                let (ref sp, sid) = self.special_tokens[sp_idx];
                if rem.starts_with(sp.as_str()) {
                    matched = Some((sp.len(), sid));
                    break;
                }
            }
            if let Some((sp_len, sid)) = matched {
                if plain_start < pos {
                    self.encode_plain(&text[plain_start..pos], &mut out);
                }
                out.push(sid);
                pos += sp_len;
                plain_start = pos;
            } else {
                pos += utf8_char_width(b0);
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if text.len() >= PARALLEL_ENCODE_MIN_BYTES {
            let splits = split_context_free_parallel(text);
            if splits.len() >= 2 {
                let mut part_outs: Vec<Vec<u32>> =
                    splits.iter().map(|s| Vec::with_capacity(s.len() / 3 + 4)).collect();
                std::thread::scope(|scope| {
                    for (slice, dst) in splits.iter().copied().zip(part_outs.iter_mut()) {
                        scope.spawn(move || {
                            self.encode_plain_serial(slice, dst);
                        });
                    }
                });
                let total_new: usize = part_outs.iter().map(Vec::len).sum();
                out.reserve(total_new);
                for p in part_outs {
                    out.extend_from_slice(&p);
                }
                return;
            }
        }
        self.encode_plain_serial(text, out);
    }

    fn encode_plain_serial(&self, text: &str, out: &mut Vec<u32>) {
        let use_cache = text.len() >= 256;
        let mut scratch = BpeWorkScratch::new(use_cache);
        if self.is_joyai {
            for_each_joyai_chunk(text, |chunk| {
                self.encode_chunk_fast(chunk, &mut scratch, out);
            });
        } else {
            for chunk in PreChunks::new(text, self.max_digits, self.include_marks) {
                self.encode_chunk_fast(chunk, &mut scratch, out);
            }
        }
    }

    #[inline]
    fn encode_chunk_fast(
        &self,
        chunk: &str,
        scratch: &mut BpeWorkScratch,
        out: &mut Vec<u32>,
    ) {
        let bytes = chunk.as_bytes();
        if bytes.is_empty() {
            return;
        }
        if bytes.len() == 1 {
            let id = self.byte_token_ids[bytes[0] as usize];
            if id != u32::MAX {
                out.push(id);
            }
            return;
        }
        if let Some(&id) = self.raw_token_to_id.get(bytes) {
            out.push(id);
            return;
        }

        let cache_hash = if bytes.len() <= MISS_CACHE_MAX_KEY && scratch.miss_cache.is_some() {
            let h = PieceMissCache::hash_bytes(bytes);
            if let Some(cached) = scratch.miss_cache.as_ref().unwrap().lookup(bytes, h) {
                out.extend_from_slice(cached);
                return;
            }
            Some(h)
        } else {
            None
        };

        let start_out_len = out.len();
        scratch.work.clear();
        scratch.work.reserve(bytes.len());
        for &b in bytes {
            let id = self.byte_token_ids[b as usize];
            if id != u32::MAX {
                scratch.work.push(id);
            }
        }

        if scratch.work.len() <= 1 {
            out.extend_from_slice(&scratch.work);
        } else if scratch.work.len() <= HEAP_MERGE_THRESHOLD {
            self.merge_small_piece(&mut scratch.work);
            out.extend_from_slice(&scratch.work);
        } else {
            self.merge_large_piece_into(scratch, out);
        }

        if let Some(h) = cache_hash
            && let Some(ref mut mc) = scratch.miss_cache
        {
            mc.insert(bytes, h, &out[start_out_len..]);
        }
    }

    #[inline]
    fn merge_small_piece(&self, work: &mut Vec<u32>) {
        while work.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..work.len() - 1 {
                if let Some(&packed) = self.merges.get(&pack_pair(work[i], work[i + 1])) {
                    let (rank, merged) = unpack_rank_id(packed);
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                        best_merged = merged;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            work[best_idx] = best_merged;
            work.remove(best_idx + 1);
        }
    }

    fn merge_large_piece_into(&self, scratch: &mut BpeWorkScratch, out: &mut Vec<u32>) {
        const NONE: u32 = u32::MAX;
        let m = scratch.work.len();
        scratch.nodes.clear();
        scratch.nodes.reserve(m);
        scratch.heap.clear();

        for (i, &tok) in scratch.work.iter().enumerate() {
            scratch.nodes.push(MergeNode {
                tok,
                prev: if i == 0 { NONE } else { (i - 1) as u32 },
                next: if i + 1 == m { NONE } else { (i + 1) as u32 },
                alive: true,
            });
        }
        for i in 0..(m - 1) {
            let lt = scratch.work[i];
            let rt = scratch.work[i + 1];
            if let Some(&packed) = self.merges.get(&pack_pair(lt, rt)) {
                let (rank, merged) = unpack_rank_id(packed);
                scratch.heap.push(MergeCand {
                    rank,
                    left: i as u32,
                    right: (i + 1) as u32,
                    left_tok: lt,
                    right_tok: rt,
                    merged,
                });
            }
        }

        while let Some(cand) = scratch.heap.pop() {
            let l = cand.left as usize;
            let r = cand.right as usize;
            if !scratch.nodes[l].alive
                || !scratch.nodes[r].alive
                || scratch.nodes[l].next != cand.right
                || scratch.nodes[l].tok != cand.left_tok
                || scratch.nodes[r].tok != cand.right_tok
            {
                continue;
            }
            scratch.nodes[l].tok = cand.merged;
            scratch.nodes[r].alive = false;
            let nxt = scratch.nodes[r].next;
            scratch.nodes[l].next = nxt;
            if nxt != NONE {
                scratch.nodes[nxt as usize].prev = cand.left;
            }

            let prv = scratch.nodes[l].prev;
            if prv != NONE {
                let pt = scratch.nodes[prv as usize].tok;
                if let Some(&packed) = self.merges.get(&pack_pair(pt, cand.merged)) {
                    let (rank, merged) = unpack_rank_id(packed);
                    scratch.heap.push(MergeCand {
                        rank,
                        left: prv,
                        right: cand.left,
                        left_tok: pt,
                        right_tok: cand.merged,
                        merged,
                    });
                }
            }
            if nxt != NONE {
                let nt = scratch.nodes[nxt as usize].tok;
                if let Some(&packed) = self.merges.get(&pack_pair(cand.merged, nt)) {
                    let (rank, merged) = unpack_rank_id(packed);
                    scratch.heap.push(MergeCand {
                        rank,
                        left: cand.left,
                        right: nxt,
                        left_tok: cand.merged,
                        right_tok: nt,
                        merged,
                    });
                }
            }
        }

        let mut cur = 0u32;
        while cur != NONE {
            let node = &scratch.nodes[cur as usize];
            out.push(node.tok);
            cur = node.next;
        }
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

fn build_raw_vocab_tables(
    vocab: &[String],
    token_to_id: &AHashMap<String, u32>,
    byte_to_char: &[char; 256],
    char_to_byte: &AHashMap<char, u8>,
) -> (AHashMap<Box<[u8]>, u32>, [u32; 256]) {
    let mut raw_token_to_id = AHashMap::with_capacity(vocab.len());
    let mut raw_buf = Vec::with_capacity(64);
    for (idx, tok) in vocab.iter().enumerate() {
        if tok.is_empty() {
            continue;
        }
        raw_buf.clear();
        let mut all_gpt2 = true;
        for ch in tok.chars() {
            if let Some(&b) = char_to_byte.get(&ch) {
                raw_buf.push(b);
            } else {
                all_gpt2 = false;
                break;
            }
        }
        if all_gpt2 {
            // Preserve `token_to_id`'s duplicate-string winner semantics (`idx as u32` in forward order).
            raw_token_to_id.insert(raw_buf.clone().into_boxed_slice(), idx as u32);
        }
    }

    let mut byte_token_ids = [u32::MAX; 256];
    for b in 0u16..=255 {
        let mut tmp = [0u8; 4];
        let s = byte_to_char[b as usize].encode_utf8(&mut tmp);
        if let Some(&id) = token_to_id.get(s) {
            byte_token_ids[b as usize] = id;
        }
    }
    (raw_token_to_id, byte_token_ids)
}

/// Partition `text` into up to `PARALLEL_ENCODE_MAX_WORKERS` non-empty slices at provably
/// context-free pre-tokenization boundaries across `Qwen35`, `GLM4/5`, and `joyai-llm`:
/// 1. Right after `\n` when followed by `[' ' | '\t']*` and a visible ASCII byte (`0x21..=0x7E`), OR
/// 2. Right after an ASCII letter `[A-Za-z]` when immediately followed by `'"'`, `','`, `':'`, `';'`, `'}'`, or `']'`.
fn split_context_free_parallel(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    if len < PARALLEL_ENCODE_MIN_BYTES {
        return vec![text];
    }
    let hw = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let n_workers = (len / (16 * 1024)).clamp(2, hw.clamp(2, PARALLEL_ENCODE_MAX_WORKERS));
    let step = len / n_workers;

    let is_safe_cut = |cut: usize| -> bool {
        if cut == 0 || cut >= len {
            return false;
        }
        if bytes[cut - 1] == b'\n' {
            let mut k = cut;
            while k < len && matches!(bytes[k], b' ' | b'\t') {
                k += 1;
            }
            if k < len && matches!(bytes[k], 0x21..=0x7E) {
                return true;
            }
        }
        bytes[cut - 1].is_ascii_alphabetic()
            && matches!(bytes[cut], b'"' | b',' | b':' | b';' | b'}' | b']')
    };

    let mut slices = Vec::with_capacity(n_workers);
    let mut prev = 0usize;
    for w in 1..n_workers {
        let target = (w * step).max(prev + 4096);
        let max_probe = ((w + 1) * step).min(len.saturating_sub(2048));
        if target >= max_probe {
            break;
        }
        let mut found = None;
        let mut p = target;
        while p < max_probe {
            if is_safe_cut(p) {
                found = Some(p);
                break;
            }
            p += 1;
        }
        if let Some(cut) = found {
            slices.push(&text[prev..cut]);
            prev = cut;
        }
    }
    if prev < len {
        slices.push(&text[prev..]);
    }
    slices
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
        let b0 = bytes[0];

        // 1. Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if b0 == b'\'' && bytes.len() >= 2 {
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

        // Fast ASCII pre-chunker path (`b0 < 0x80`), falling through cleanly whenever a
        // multi-byte UTF-8 boundary could extend the current token.
        if b0 < 0x80 {
            if b0.is_ascii_alphabetic() {
                let mut end = 1usize;
                while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                    end += 1;
                }
                if end < bytes.len() && bytes[end] >= 0x80 {
                    end += take_while_len(&s[end..], |ch| self.is_word_char(ch));
                }
                let (chunk, tail) = s.split_at(end);
                self.rest = tail;
                return Some(chunk);
            }
            if b0 != b'\r' && b0 != b'\n' && !b0.is_ascii_digit() && bytes.len() > 1 {
                let b1 = bytes[1];
                if b1.is_ascii_alphabetic() {
                    let mut end = 2usize;
                    while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                        end += 1;
                    }
                    if end < bytes.len() && bytes[end] >= 0x80 {
                        end += take_while_len(&s[end..], |ch| self.is_word_char(ch));
                    }
                    let (chunk, tail) = s.split_at(end);
                    self.rest = tail;
                    return Some(chunk);
                }
            }
            if b0.is_ascii_digit() {
                let mut end = 1usize;
                if self.max_digits > 1 {
                    while end < bytes.len() && end < self.max_digits && bytes[end].is_ascii_digit()
                    {
                        end += 1;
                    }
                    if end < self.max_digits && end < bytes.len() && bytes[end] >= 0x80 {
                        let mut u_end = 0usize;
                        let mut u_cnt = 0usize;
                        for (idx, ch) in s.char_indices() {
                            if u_cnt < self.max_digits && ch.is_numeric() {
                                u_end = idx + ch.len_utf8();
                                u_cnt += 1;
                            } else {
                                break;
                            }
                        }
                        end = u_end;
                    }
                }
                let (chunk, tail) = s.split_at(end);
                self.rest = tail;
                return Some(chunk);
            }
            // 4 (ASCII fast path): ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
            let ascii_sym_off = if is_ascii_punct_byte(b0) {
                Some(0usize)
            } else if b0 == b' ' && bytes.len() > 1 && is_ascii_punct_byte(bytes[1]) {
                Some(1usize)
            } else {
                None
            };
            if let Some(off) = ascii_sym_off {
                let mut end = off + 1;
                while end < bytes.len() && is_ascii_punct_byte(bytes[end]) {
                    end += 1;
                }
                if end == bytes.len() || bytes[end] < 0x80 {
                    // Check if any ASCII control non-whitespace symbol `< 0x20` continues the run:
                    while end < bytes.len()
                        && bytes[end] < 0x80
                        && !bytes[end].is_ascii_whitespace()
                        && !bytes[end].is_ascii_alphanumeric()
                    {
                        end += 1;
                    }
                    if end == bytes.len() || bytes[end] < 0x80 {
                        while end < bytes.len() && matches!(bytes[end], b'\r' | b'\n') {
                            end += 1;
                        }
                        let (chunk, tail) = s.split_at(end);
                        self.rest = tail;
                        return Some(chunk);
                    }
                }
            }
            // 5 (ASCII fast path): whitespace (`ws_end >= 2 || b0 != b' '` or EOF so `" <non-ascii-sym>"` falls through to Rule 4)
            if b0.is_ascii_whitespace() {
                let mut ws_end = 1usize;
                let mut last_nl_end = if b0 == b'\r' || b0 == b'\n' {
                    Some(1usize)
                } else {
                    None
                };
                while ws_end < bytes.len() && bytes[ws_end].is_ascii_whitespace() {
                    if bytes[ws_end] == b'\r' || bytes[ws_end] == b'\n' {
                        last_nl_end = Some(ws_end + 1);
                    }
                    ws_end += 1;
                }
                if (ws_end == bytes.len() || bytes[ws_end] < 0x80)
                    && (ws_end >= 2 || b0 != b' ' || ws_end == bytes.len())
                {
                    let cut = if let Some(nl) = last_nl_end {
                        nl
                    } else if ws_end < bytes.len() && ws_end > 1 {
                        ws_end - 1
                    } else {
                        ws_end
                    };
                    let (chunk, tail) = s.split_at(cut);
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
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    let mut non_num_start = 0usize;
    while pos < bytes.len() {
        let b = bytes[pos];
        if b < 0x80 {
            if b.is_ascii_digit() {
                if non_num_start < pos {
                    for_each_joyai_cjk_split(&text[non_num_start..pos], &mut emit);
                }
                let mut chunk_start = pos;
                let mut count = 0usize;
                while pos < bytes.len() {
                    let db = bytes[pos];
                    if db.is_ascii_digit() {
                        pos += 1;
                        count += 1;
                    } else if db >= 0x80 {
                        let ch = text[pos..].chars().next().unwrap();
                        if ch.is_numeric() {
                            pos += ch.len_utf8();
                            count += 1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                    if count == 3 {
                        emit(&text[chunk_start..pos]);
                        chunk_start = pos;
                        count = 0;
                    }
                }
                if count > 0 {
                    emit(&text[chunk_start..pos]);
                }
                non_num_start = pos;
            } else {
                pos += 1;
            }
        } else {
            let ch = text[pos..].chars().next().unwrap();
            if ch.is_numeric() {
                if non_num_start < pos {
                    for_each_joyai_cjk_split(&text[non_num_start..pos], &mut emit);
                }
                let mut chunk_start = pos;
                let mut count = 0usize;
                while pos < bytes.len() {
                    let dc = text[pos..].chars().next().unwrap();
                    if !dc.is_numeric() {
                        break;
                    }
                    pos += dc.len_utf8();
                    count += 1;
                    if count == 3 {
                        emit(&text[chunk_start..pos]);
                        chunk_start = pos;
                        count = 0;
                    }
                }
                if count > 0 {
                    emit(&text[chunk_start..pos]);
                }
                non_num_start = pos;
            } else {
                pos += ch.len_utf8();
            }
        }
    }
    if non_num_start < text.len() {
        for_each_joyai_cjk_split(&text[non_num_start..], &mut emit);
    }
}

fn for_each_joyai_cjk_split<'a>(text: &'a str, emit: &mut impl FnMut(&'a str)) {
    // `\u{3040}..=\u{30FF}` (lead byte 0xE3) and `\u{4E00}..=\u{9FA5}` (lead bytes 0xE4..=0xE9):
    // if no byte in `0xE3..=0xE9` appears, skip Pass-2 CJK char scanning completely!
    if !text.as_bytes().iter().any(|&b| matches!(b, 0xE3..=0xE9)) {
        for chunk in JoyaiTailChunks::new(text) {
            emit(chunk);
        }
        return;
    }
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
        let b0 = bytes[0];

        if b0 < 0x80 {
            if is_ascii_punct_byte(b0) {
                if bytes.len() > 1 && bytes[1].is_ascii_alphabetic() {
                    let mut end = 2usize;
                    while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                        end += 1;
                    }
                    let (chunk, tail) = s.split_at(end);
                    self.rest = tail;
                    return Some(chunk);
                }
                let mut end = 1usize;
                while end < bytes.len() && is_ascii_punct_byte(bytes[end]) {
                    end += 1;
                }
                if end < bytes.len() && bytes[end] >= 0x80 {
                    end += take_while_len(&s[end..], is_punct_or_symbol);
                }
                while end < bytes.len() && matches!(bytes[end], b'\r' | b'\n') {
                    end += 1;
                }
                let (chunk, tail) = s.split_at(end);
                self.rest = tail;
                return Some(chunk);
            }
            if b0.is_ascii_alphabetic() {
                let mut end = 1usize;
                while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                    end += 1;
                }
                if end < bytes.len() && bytes[end] >= 0x80 {
                    end += take_while_len(&s[end..], is_letter_or_mark);
                }
                let (chunk, tail) = s.split_at(end);
                self.rest = tail;
                return Some(chunk);
            }
            if b0 != b'\r' && b0 != b'\n' && bytes.len() > 1 && bytes[1].is_ascii_alphabetic() {
                let mut end = 2usize;
                while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                    end += 1;
                }
                if end < bytes.len() && bytes[end] >= 0x80 {
                    end += take_while_len(&s[end..], is_letter_or_mark);
                }
                let (chunk, tail) = s.split_at(end);
                self.rest = tail;
                return Some(chunk);
            }
            if b0 == b' ' && bytes.len() > 1 && is_ascii_punct_byte(bytes[1]) {
                let mut end = 2usize;
                while end < bytes.len() && is_ascii_punct_byte(bytes[end]) {
                    end += 1;
                }
                if end < bytes.len() && bytes[end] >= 0x80 {
                    end += take_while_len(&s[end..], is_punct_or_symbol);
                }
                while end < bytes.len() && matches!(bytes[end], b'\r' | b'\n') {
                    end += 1;
                }
                let (chunk, tail) = s.split_at(end);
                self.rest = tail;
                return Some(chunk);
            }
            if b0.is_ascii_whitespace() {
                let mut ws_end = 1usize;
                let mut last_nl_end = if b0 == b'\r' || b0 == b'\n' {
                    Some(1usize)
                } else {
                    None
                };
                while ws_end < bytes.len() && bytes[ws_end].is_ascii_whitespace() {
                    if bytes[ws_end] == b'\r' || bytes[ws_end] == b'\n' {
                        last_nl_end = Some(ws_end + 1);
                    }
                    ws_end += 1;
                }
                if (ws_end == bytes.len() || bytes[ws_end] < 0x80)
                    && (ws_end >= 2 || b0 != b' ' || ws_end == bytes.len())
                {
                    let cut = if let Some(nl) = last_nl_end {
                        nl
                    } else if ws_end < bytes.len() && ws_end > 1 {
                        ws_end - 1
                    } else {
                        ws_end
                    };
                    let (chunk, tail) = s.split_at(cut);
                    self.rest = tail;
                    return Some(chunk);
                }
            }
        }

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

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_tokenizer(pre: &str) -> BpeTokenizer {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let mut vocab: Vec<String> = (0u16..=255)
            .map(|b| byte_to_char[b as usize].to_string())
            .collect();
        let mut token_types = vec![1i32; 256];
        let mut merges_raw: Vec<String> = Vec::new();

        let gpt2_str = |raw: &[u8]| -> String {
            raw.iter().map(|&b| byte_to_char[b as usize]).collect()
        };

        let mut add_merge_chain = |word: &[u8]| {
            let mut cur_syms: Vec<String> =
                word.iter().map(|&b| byte_to_char[b as usize].to_string()).collect();
            while cur_syms.len() >= 2 {
                let a = cur_syms[0].clone();
                let b = cur_syms[1].clone();
                let merged = format!("{a}{b}");
                if !vocab.contains(&merged) {
                    vocab.push(merged.clone());
                    token_types.push(1);
                    merges_raw.push(format!("{a} {b}"));
                }
                cur_syms.remove(1);
                cur_syms[0] = merged;
            }
        };

        for w in [
            &b" fn"[..],
            b" let",
            b" pub",
            b" return",
            b" struct",
            b"    ",
            b"        ",
            b" ->",
            b"{\n",
            b"};\n",
            b"\":\"",
            b"\",\"",
            b"hello",
            b" world",
            b"123",
            b"====",
            b"--------",
            "世界".as_bytes(),
            "Łódź".as_bytes(),
        ] {
            add_merge_chain(w);
        }
        // Duplicate / tie-breaking merge pairs for long-piece heap-merge parity:
        let eq1 = gpt2_str(b"=");
        let eq2 = gpt2_str(b"==");
        let eq4 = gpt2_str(b"====");
        let _ = (eq1, eq2, eq4);

        // Add special tokens (CONTROL = 3, USER_DEFINED = 4)
        for (sp, tt) in [
            ("<|im_start|>", 3),
            ("<|im_end|>", 3),
            ("<|endoftext|>", 3),
            ("<｜begin▁of▁sentence｜>", 4),
            ("<｜Assistant｜>", 4),
            ("<think>", 4),
            ("</think>", 4),
        ] {
            vocab.push(sp.to_owned());
            token_types.push(tt);
        }

        let mut token_to_id = AHashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }
        let mut special_tokens = Vec::new();
        for (idx, tok) in vocab.iter().enumerate() {
            let tt = token_types[idx];
            if (tt == 3 || tt == 4) && !tok.is_empty() {
                special_tokens.push((tok.clone(), idx as u32));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut special_first_byte = [false; 256];
        let mut special_buckets: Box<[Vec<usize>; 256]> =
            Box::new(std::array::from_fn(|_| Vec::new()));
        for (sp_idx, (sp, _)) in special_tokens.iter().enumerate() {
            let b0 = sp.as_bytes()[0] as usize;
            special_first_byte[b0] = true;
            special_buckets[b0].push(sp_idx);
        }

        let mut merges = AHashMap::new();
        for (rank, entry) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = entry.split_once(' ')
                && let (Some(&id_a), Some(&id_b)) = (token_to_id.get(a), token_to_id.get(b))
            {
                let combined = format!("{a}{b}");
                if let Some(&merged_id) = token_to_id.get(&combined) {
                    merges.insert(pack_pair(id_a, id_b), pack_rank_id(rank as u32, merged_id));
                }
            }
        }
        let (raw_token_to_id, byte_token_ids) =
            build_raw_vocab_tables(&vocab, &token_to_id, &byte_to_char, &char_to_byte);
        let is_glm = matches!(pre, "glm4" | "glm5");
        let is_joyai = matches!(pre, "joyai-llm" | "hy-v4");
        let eos_id = token_to_id["<|endoftext|>"];

        BpeTokenizer {
            vocab,
            token_to_id,
            raw_token_to_id,
            byte_token_ids,
            merges,
            special_tokens,
            special_first_byte,
            special_buckets,
            byte_to_char,
            char_to_byte,
            max_digits: if is_glm { 3 } else { 1 },
            include_marks: !is_glm,
            is_joyai,
            eos_token_id: eos_id,
            eos_token_ids: vec![eos_id],
            bos_token_id: eos_id,
            pad_token_id: eos_id,
        }
    }

    /// Unoptimized scalar reference encoder mirroring the original `O(M^2)` + `char_indices` implementation.
    fn encode_scalar_reference(tok: &BpeTokenizer, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        let encode_piece = |chunk: &str, out: &mut Vec<u32>| {
            let mut bpe_buf = String::with_capacity(chunk.len() * 2);
            for &b in chunk.as_bytes() {
                bpe_buf.push(tok.byte_to_char[b as usize]);
            }
            if let Some(&id) = tok.token_to_id.get(&bpe_buf) {
                out.push(id);
                return;
            }
            let mut work = Vec::new();
            for ch in bpe_buf.chars() {
                let mut tmp = [0u8; 4];
                let s = ch.encode_utf8(&mut tmp);
                if let Some(&id) = tok.token_to_id.get(s) {
                    work.push(id);
                }
            }
            while work.len() >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_idx = usize::MAX;
                let mut best_merged = 0u32;
                for i in 0..work.len() - 1 {
                    if let Some(&packed) = tok.merges.get(&pack_pair(work[i], work[i + 1])) {
                        let (rank, merged) = unpack_rank_id(packed);
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = i;
                            best_merged = merged;
                        }
                    }
                }
                if best_idx == usize::MAX {
                    break;
                }
                work[best_idx] = best_merged;
                work.remove(best_idx + 1);
            }
            out.extend_from_slice(&work);
        };

        let encode_plain_ref = |plain: &str, out: &mut Vec<u32>| {
            if tok.is_joyai {
                let mut non_num_start = 0usize;
                let mut iter = plain.char_indices().peekable();
                let emit_cjk = |seg: &str, out: &mut Vec<u32>| {
                    let mut nc = 0usize;
                    let mut it2 = seg.char_indices().peekable();
                    while let Some(&(i, c)) = it2.peek() {
                        if is_joyai_cjk(c) {
                            if nc < i {
                                for ch in scalar_joyai_tail(&seg[nc..i]) {
                                    encode_piece(ch, out);
                                }
                            }
                            let rs = i;
                            let mut re = i;
                            while let Some(&(j, cc)) = it2.peek() {
                                if !is_joyai_cjk(cc) {
                                    break;
                                }
                                it2.next();
                                re = j + cc.len_utf8();
                            }
                            encode_piece(&seg[rs..re], out);
                            nc = re;
                        } else {
                            it2.next();
                        }
                    }
                    if nc < seg.len() {
                        for ch in scalar_joyai_tail(&seg[nc..]) {
                            encode_piece(ch, out);
                        }
                    }
                };
                while let Some(&(i, c)) = iter.peek() {
                    if c.is_numeric() {
                        if non_num_start < i {
                            emit_cjk(&plain[non_num_start..i], out);
                        }
                        let mut cs = i;
                        let mut cnt = 0usize;
                        while let Some(&(j, dc)) = iter.peek() {
                            if !dc.is_numeric() {
                                break;
                            }
                            iter.next();
                            cnt += 1;
                            let np = j + dc.len_utf8();
                            if cnt == 3 {
                                encode_piece(&plain[cs..np], out);
                                cs = np;
                                cnt = 0;
                            }
                            non_num_start = np;
                        }
                        if cnt > 0 {
                            encode_piece(&plain[cs..non_num_start], out);
                        }
                    } else {
                        iter.next();
                    }
                }
                if non_num_start < plain.len() {
                    emit_cjk(&plain[non_num_start..], out);
                }
            } else {
                for ch in scalar_pre_chunks(plain, tok.max_digits, tok.include_marks) {
                    encode_piece(ch, out);
                }
            }
        };

        if !allow_special || tok.special_tokens.is_empty() {
            encode_plain_ref(text, &mut out);
            return out;
        }
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        while pos < text.len() {
            let rem = &text[pos..];
            if let Some(&(ref sp, sid)) = tok
                .special_tokens
                .iter()
                .find(|(sp, _)| rem.starts_with(sp.as_str()))
            {
                if plain_start < pos {
                    encode_plain_ref(&text[plain_start..pos], &mut out);
                }
                out.push(sid);
                pos += sp.len();
                plain_start = pos;
            } else {
                pos += rem.chars().next().unwrap().len_utf8();
            }
        }
        if plain_start < text.len() {
            encode_plain_ref(&text[plain_start..], &mut out);
        }
        out
    }

    fn scalar_pre_chunks(mut rest: &str, max_digits: usize, include_marks: bool) -> Vec<&str> {
        let is_wc = |c: char| {
            if include_marks {
                is_letter_or_mark(c)
            } else {
                is_letter(c)
            }
        };
        let mut out = Vec::new();
        while !rest.is_empty() {
            let s = rest;
            let bytes = s.as_bytes();
            if bytes[0] == b'\'' && bytes.len() >= 2 {
                let b1 = bytes[1].to_ascii_lowercase();
                if matches!(b1, b's' | b't' | b'm' | b'd') {
                    let (c, t) = s.split_at(2);
                    out.push(c);
                    rest = t;
                    continue;
                }
                if bytes.len() >= 3 {
                    let b2 = bytes[2].to_ascii_lowercase();
                    if (b1 == b'r' && b2 == b'e')
                        || (b1 == b'v' && b2 == b'e')
                        || (b1 == b'l' && b2 == b'l')
                    {
                        let (c, t) = s.split_at(3);
                        out.push(c);
                        rest = t;
                        continue;
                    }
                }
            }
            let mut chars = s.char_indices();
            let (_, c0) = chars.next().unwrap();
            if is_wc(c0) {
                let mut end = c0.len_utf8();
                for (idx, ch) in chars {
                    if is_wc(ch) {
                        end = idx + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                let (c, t) = s.split_at(end);
                out.push(c);
                rest = t;
                continue;
            }
            if c0 != '\r'
                && c0 != '\n'
                && !is_letter(c0)
                && !c0.is_numeric()
                && let Some((idx1, c1)) = chars.next()
                && is_wc(c1)
            {
                let mut end = idx1 + c1.len_utf8();
                for (idx, ch) in chars {
                    if is_wc(ch) {
                        end = idx + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                let (c, t) = s.split_at(end);
                out.push(c);
                rest = t;
                continue;
            }
            if c0.is_numeric() {
                let mut end = c0.len_utf8();
                if max_digits > 1 {
                    let mut cnt = 1usize;
                    for (idx, ch) in chars {
                        if cnt < max_digits && ch.is_numeric() {
                            end = idx + ch.len_utf8();
                            cnt += 1;
                        } else {
                            break;
                        }
                    }
                }
                let (c, t) = s.split_at(end);
                out.push(c);
                rest = t;
                continue;
            }
            let mut sym_start = None;
            if !c0.is_whitespace() && !is_wc(c0) && !c0.is_numeric() {
                sym_start = Some(0usize);
            } else if c0 == ' '
                && let Some(c1) = s[1..].chars().next()
                && !c1.is_whitespace()
                && !is_wc(c1)
                && !c1.is_numeric()
            {
                sym_start = Some(1usize);
            }
            if let Some(off) = sym_start {
                let mut end = off;
                for (idx, ch) in s[off..].char_indices() {
                    if !ch.is_whitespace() && !is_wc(ch) && !ch.is_numeric() {
                        end = off + idx + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                while end < s.len() && matches!(bytes[end], b'\r' | b'\n') {
                    end += 1;
                }
                let (c, t) = s.split_at(end);
                out.push(c);
                rest = t;
                continue;
            }
            if c0.is_whitespace() {
                let mut ws_end = 0usize;
                let mut last_nl = None;
                for (idx, ch) in s.char_indices() {
                    if ch.is_whitespace() {
                        ws_end = idx + ch.len_utf8();
                        if ch == '\r' || ch == '\n' {
                            last_nl = Some(ws_end);
                        }
                    } else {
                        break;
                    }
                }
                let cut = last_nl.unwrap_or_else(|| whitespace_non_nl_cut(s, ws_end));
                let (c, t) = s.split_at(cut);
                out.push(c);
                rest = t;
                continue;
            }
            let (c, t) = s.split_at(c0.len_utf8());
            out.push(c);
            rest = t;
        }
        out
    }

    fn scalar_joyai_tail(mut rest: &str) -> Vec<&str> {
        let mut out = Vec::new();
        while !rest.is_empty() {
            let s = rest;
            let bytes = s.as_bytes();
            let (_, c0) = s.char_indices().next().unwrap();
            if is_ascii_punct(c0) {
                let off1 = c0.len_utf8();
                if let Some(c1) = s[off1..].chars().next()
                    && c1.is_ascii_alphabetic()
                {
                    let end = off1 + take_while_len(&s[off1..], |ch| ch.is_ascii_alphabetic());
                    let (c, t) = s.split_at(end);
                    out.push(c);
                    rest = t;
                    continue;
                }
            }
            if is_letter_or_mark(c0) {
                let end = take_while_len(s, is_letter_or_mark);
                let (c, t) = s.split_at(end);
                out.push(c);
                rest = t;
                continue;
            }
            if c0 != '\r' && c0 != '\n' && !is_letter(c0) && !is_punct_or_symbol(c0) {
                let off1 = c0.len_utf8();
                if let Some(c1) = s[off1..].chars().next()
                    && is_letter_or_mark(c1)
                {
                    let end = off1 + take_while_len(&s[off1..], is_letter_or_mark);
                    let (c, t) = s.split_at(end);
                    out.push(c);
                    rest = t;
                    continue;
                }
            }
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
                let (c, t) = s.split_at(end);
                out.push(c);
                rest = t;
                continue;
            }
            if c0.is_whitespace() {
                let mut ws_end = 0usize;
                let mut last_nl = None;
                for (idx, ch) in s.char_indices() {
                    if ch.is_whitespace() {
                        ws_end = idx + ch.len_utf8();
                        if ch == '\r' || ch == '\n' {
                            last_nl = Some(ws_end);
                        }
                    } else {
                        break;
                    }
                }
                let cut = last_nl.unwrap_or_else(|| whitespace_non_nl_cut(s, ws_end));
                let (c, t) = s.split_at(cut);
                out.push(c);
                rest = t;
                continue;
            }
            let (c, t) = s.split_at(c0.len_utf8());
            out.push(c);
            rest = t;
        }
        out
    }

    #[test]
    fn fast_bpe_matches_scalar_reference_across_all_pretokenizers_and_parallel_corpora() {
        let mut big_code = String::with_capacity(96 * 1024);
        for i in 0..900 {
            big_code.push_str(&format!(
                "pub fn compute_block_{i}(x: usize) -> Result<usize, &'static str> {{\n\tfoo_bar({i});\n    let cafe\u{0301} = \"Łódź 世界 🚀 ==== -------- ============================================\";\n    if x > 12345 {{ return Ok(x); }} else {{ return Err(\"don't fail'LL\"); }}\n}}\n\n"
            ));
        }
        let mut minified_json = String::with_capacity(96 * 1024);
        minified_json.push('[');
        for i in 0..1100 {
            if i > 0 {
                minified_json.push(',');
            }
            minified_json.push_str(&format!(
                "{{\"id\":{i},\"name\":\"alphaBetaGamma\",\"tags\":[\"rust\",\"hip\",\"wmma\"],\"sep\":\"================================================\",\"cjk\":\"こんにちは世界\"}}"
            ));
        }
        minified_json.push(']');

        let special_mix = format!(
            "<｜begin▁of▁sentence｜><|im_start|>user\n{}\n<not_a_special_token>\tindent\t\tdouble<|im_end|>\n<｜Assistant｜><think>reasoning 1234567 ١٢٣٤</think>",
            &big_code[..40_000]
        );

        for pre in ["qwen35", "glm5", "joyai-llm"] {
            let tok = build_synthetic_tokenizer(pre);
            for (label, corpus) in [
                ("big_code", big_code.as_str()),
                ("minified_json", minified_json.as_str()),
                ("special_mix", special_mix.as_str()),
            ] {
                for allow_sp in [false, true] {
                    let fast = tok.encode(corpus, allow_sp);
                    let reference = encode_scalar_reference(&tok, corpus, allow_sp);
                    assert_eq!(
                        fast, reference,
                        "token mismatch for pre={pre}, corpus={label}, allow_special={allow_sp}"
                    );
                    if !allow_sp {
                        assert_eq!(tok.decode(&fast, false), corpus);
                    }
                }
            }
        }

        // If a local GGUF shard is available (via `AIRIG_BENCH_GGUF` or standard XDG discovery),
        // verify 100% 0-diff parity and print real MB/s throughput on the full model vocabulary!
        let cand_shard = std::env::var("AIRIG_BENCH_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| crate::gguf::discover_model_shards().into_iter().next());
        if let Some(shard_path) = cand_shard
            && let Ok(gset) = GgufModelSet::open(&[shard_path])
            && let Ok(real_tok) = BpeTokenizer::from_gguf(&gset)
        {
            for (label, corpus) in [
                ("code_256k", big_code.repeat(3)),
                ("minified_json_256k", minified_json.repeat(3)),
            ] {
                let t_ref = std::time::Instant::now();
                let ref_ids = encode_scalar_reference(&real_tok, &corpus, true);
                let ref_ms = t_ref.elapsed().as_secs_f64() * 1000.0;

                // Warm once then measure 5 iterations:
                let fast_ids = real_tok.encode(&corpus, true);
                assert_eq!(fast_ids, ref_ids, "real GGUF 0-diff parity failed on {label}");
                let iters = 5usize;
                let t_fast = std::time::Instant::now();
                for _ in 0..iters {
                    std::hint::black_box(real_tok.encode(&corpus, true));
                }
                let fast_ms = (t_fast.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
                let mb_s = (corpus.len() as f64 / (1024.0 * 1024.0)) / (fast_ms / 1000.0);
                println!(
                    "  Real GGUF BPE ({label}, {} KiB, {} toks): scalar={ref_ms:.2} ms -> fast={fast_ms:.2} ms ({:.2}x, {mb_s:.1} MB/s, 0 diff)",
                    corpus.len() / 1024,
                    fast_ids.len(),
                    ref_ms / fast_ms.max(1e-6)
                );
            }
        }
    }
}
