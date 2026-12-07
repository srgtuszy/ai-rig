use ahash::{AHashMap, AHashSet};
use airig_gguf::BpeTokenizer;
use serde_json::Value;
use std::collections::VecDeque;
use thiserror::Error;

pub const INVALID_STATE: u16 = u16::MAX;
const MAX_DFA_STATES: usize = 8192;

#[derive(Debug, Error)]
pub enum GrammarError {
    #[error("Invalid JSON schema: {0}")]
    InvalidSchema(String),
    #[error("Compiled DFA exceeded {MAX_DFA_STATES} states")]
    StateExplosion,
}

#[derive(Clone)]
struct NfaState {
    edges: Vec<(u8, u8, usize)>, // inclusive byte range [lo, hi] -> target
    eps: Vec<usize>,
}

struct NfaBuilder {
    states: Vec<NfaState>,
}

impl NfaBuilder {
    fn new() -> Self {
        Self { states: Vec::new() }
    }

    fn new_state(&mut self) -> usize {
        let id = self.states.len();
        self.states.push(NfaState {
            edges: Vec::new(),
            eps: Vec::new(),
        });
        id
    }

    fn add_eps(&mut self, from: usize, to: usize) {
        self.states[from].eps.push(to);
    }

    fn add_range(&mut self, from: usize, lo: u8, hi: u8, to: usize) {
        self.states[from].edges.push((lo, hi, to));
    }

    fn add_literal(&mut self, from: usize, s: &str, to: usize) {
        let mut cur = from;
        let bytes = s.as_bytes();
        if bytes.is_empty() {
            self.add_eps(from, to);
            return;
        }
        for (idx, &b) in bytes.iter().enumerate() {
            let nxt = if idx + 1 == bytes.len() {
                to
            } else {
                self.new_state()
            };
            self.add_range(cur, b, b, nxt);
            cur = nxt;
        }
    }

    fn add_ws(&mut self, from: usize, to: usize) {
        let loop_s = self.new_state();
        self.add_eps(from, loop_s);
        self.add_eps(loop_s, to);
        for b in [b' ', b'\t', b'\r', b'\n'] {
            self.add_range(loop_s, b, b, loop_s);
        }
    }

    fn add_json_string(&mut self, from: usize, to: usize) {
        let body = self.new_state();
        let esc = self.new_state();
        self.add_range(from, b'"', b'"', body);
        self.add_range(body, b'"', b'"', to);
        // Printable ASCII excluding quote (34) and backslash (92)
        self.add_range(body, 0x20, 0x21, body);
        self.add_range(body, 0x23, 0x5b, body);
        self.add_range(body, 0x5d, 0x7e, body);
        // Multi-byte UTF-8 continuation/leading bytes
        self.add_range(body, 0x80, 0xf4, body);
        // Escapes: \ followed by valid escape char
        self.add_range(body, b'\\', b'\\', esc);
        for &e in b"\"\\/bfnrtu" {
            self.add_range(esc, e, e, body);
        }
    }

    fn add_json_int(&mut self, from: usize, to: usize) {
        let sign_or_d = self.new_state();
        let digits = self.new_state();
        self.add_eps(from, sign_or_d);
        self.add_range(from, b'-', b'-', sign_or_d);
        self.add_range(sign_or_d, b'0', b'9', digits);
        self.add_range(digits, b'0', b'9', digits);
        self.add_eps(digits, to);
    }

    fn add_json_number(&mut self, from: usize, to: usize) {
        let int_end = self.new_state();
        self.add_json_int(from, int_end);
        self.add_eps(int_end, to);

        let frac_d = self.new_state();
        let frac_loop = self.new_state();
        self.add_range(int_end, b'.', b'.', frac_d);
        self.add_range(frac_d, b'0', b'9', frac_loop);
        self.add_range(frac_loop, b'0', b'9', frac_loop);
        self.add_eps(frac_loop, to);
    }

    fn add_json_bool(&mut self, from: usize, to: usize) {
        self.add_literal(from, "true", to);
        self.add_literal(from, "false", to);
    }

    fn add_json_scalar_any(&mut self, from: usize, to: usize) {
        self.add_json_string(from, to);
        self.add_json_number(from, to);
        self.add_json_bool(from, to);
        self.add_literal(from, "null", to);
    }

    fn build_schema_value(
        &mut self,
        schema: &Value,
        from: usize,
        to: usize,
        depth: usize,
    ) -> Result<(), GrammarError> {
        if depth > 6 {
            self.add_json_scalar_any(from, to);
            return Ok(());
        }

        if let Some(arr) = schema.get("enum").and_then(|v| v.as_array()) {
            if arr.is_empty() {
                return Err(GrammarError::InvalidSchema("empty enum".into()));
            }
            for item in arr {
                let lit = serde_json::to_string(item)
                    .map_err(|e| GrammarError::InvalidSchema(e.to_string()))?;
                self.add_literal(from, &lit, to);
            }
            return Ok(());
        }

        let ty = schema.get("type").and_then(|v| v.as_str()).unwrap_or("object");
        match ty {
            "string" => self.add_json_string(from, to),
            "integer" => self.add_json_int(from, to),
            "number" => self.add_json_number(from, to),
            "boolean" => self.add_json_bool(from, to),
            "null" => self.add_literal(from, "null", to),
            "array" => {
                let open = self.new_state();
                let first = self.new_state();
                let after = self.new_state();
                let sep = self.new_state();
                let close = self.new_state();
                self.add_range(from, b'[', b'[', open);
                self.add_ws(open, close);
                self.add_range(close, b']', b']', to);
                self.add_ws(open, first);

                let item_schema = schema.get("items").unwrap_or(&Value::Null);
                if item_schema.is_object() {
                    self.build_schema_value(item_schema, first, after, depth + 1)?;
                } else {
                    self.add_json_scalar_any(first, after);
                }
                self.add_ws(after, close);
                self.add_range(after, b',', b',', sep);
                self.add_ws(sep, first);
            }
            "object" => {
                let props = schema.get("properties").and_then(|v| v.as_object());
                let Some(props) = props else {
                    // Generic flat key-value JSON object fallback when no `properties` given.
                    let open = self.new_state();
                    let k_start = self.new_state();
                    let k_end = self.new_state();
                    let colon = self.new_state();
                    let v_end = self.new_state();
                    let close = self.new_state();
                    self.add_range(from, b'{', b'{', open);
                    self.add_ws(open, close);
                    self.add_range(close, b'}', b'}', to);
                    self.add_ws(open, k_start);
                    self.add_json_string(k_start, k_end);
                    self.add_ws(k_end, colon);
                    self.add_range(colon, b':', b':', v_end);
                    let v_s = self.new_state();
                    let v_a = self.new_state();
                    self.add_ws(v_end, v_s);
                    self.add_json_scalar_any(v_s, v_a);
                    self.add_ws(v_a, close);
                    let comma = self.new_state();
                    self.add_range(v_a, b',', b',', comma);
                    self.add_ws(comma, k_start);
                    return Ok(());
                };

                let required: AHashSet<&str> = schema
                    .get("required")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                    .unwrap_or_default();

                let keys: Vec<(&String, &Value)> = props.iter().collect();
                if keys.is_empty() {
                    let open = self.new_state();
                    let close = self.new_state();
                    self.add_range(from, b'{', b'{', open);
                    self.add_ws(open, close);
                    self.add_range(close, b'}', b'}', to);
                    return Ok(());
                }

                let open = self.new_state();
                self.add_range(from, b'{', b'{', open);
                let after_open = self.new_state();
                self.add_ws(open, after_open);

                // For small objects (<= 4 properties), track emitted-key bitmask (max 16 masks) so ANY key order works
                // including CoT order ("thought" -> "tool" -> "args") while enforcing all `required` keys!
                if keys.len() <= 4 {
                    let n = keys.len();
                    let full_states = 1usize << n;
                    let mut req_mask = 0usize;
                    for (i, (kname, _)) in keys.iter().enumerate() {
                        if required.is_empty() || required.contains(kname.as_str()) {
                            req_mask |= 1usize << i;
                        }
                    }
                    // mask -> (state_before_first_or_comma, state_after_value)
                    let start_per_mask: Vec<usize> = (0..full_states).map(|_| self.new_state()).collect();
                    let next_per_mask: Vec<usize> = (0..full_states).map(|_| self.new_state()).collect();
                    self.add_eps(after_open, start_per_mask[0]);

                    for mask in 0..full_states {
                        if (mask & req_mask) == req_mask {
                            self.add_range(next_per_mask[mask], b'}', b'}', to);
                        }
                        if mask != 0 && mask + 1 < full_states {
                            let comma = self.new_state();
                            self.add_range(next_per_mask[mask], b',', b',', comma);
                            self.add_ws(comma, start_per_mask[mask]);
                        } else if mask == 0 {
                            // Empty `{}` allowed if req_mask == 0 (already handled above via next_per_mask[0]!).
                            if req_mask == 0 {
                                self.add_eps(after_open, next_per_mask[0]);
                            }
                        }

                        for (i, (kname, kschema)) in keys.iter().enumerate() {
                            if (mask & (1 << i)) != 0 {
                                continue;
                            }
                            let lit = serde_json::to_string(kname)
                                .map_err(|e| GrammarError::InvalidSchema(e.to_string()))?;
                            let after_k = self.new_state();
                            self.add_literal(start_per_mask[mask], &lit, after_k);
                            let colon = self.new_state();
                            self.add_ws(after_k, colon);
                            let after_colon = self.new_state();
                            self.add_range(colon, b':', b':', after_colon);
                            let v_start = self.new_state();
                            self.add_ws(after_colon, v_start);
                            let after_val = self.new_state();
                            self.build_schema_value(kschema, v_start, after_val, depth + 1)?;
                            self.add_ws(after_val, next_per_mask[mask | (1 << i)]);
                        }
                    }
                } else {
                    // For larger objects (> 4 properties), loop allowed keys cleanly in O(keys) states.
                    let loop_end = self.new_state();
                    let comma = self.new_state();
                    let entry = self.new_state();
                    self.add_eps(after_open, entry);
                    if required.is_empty() {
                        self.add_range(after_open, b'}', b'}', to);
                    }
                    self.add_range(loop_end, b'}', b'}', to);
                    self.add_range(loop_end, b',', b',', comma);
                    self.add_ws(comma, entry);
                    for (kname, kschema) in keys {
                        let lit = serde_json::to_string(kname)
                            .map_err(|e| GrammarError::InvalidSchema(e.to_string()))?;
                        let after_k = self.new_state();
                        self.add_literal(entry, &lit, after_k);
                        let colon = self.new_state();
                        self.add_ws(after_k, colon);
                        let after_colon = self.new_state();
                        self.add_range(colon, b':', b':', after_colon);
                        let v_start = self.new_state();
                        self.add_ws(after_colon, v_start);
                        let after_val = self.new_state();
                        self.build_schema_value(kschema, v_start, after_val, depth + 1)?;
                        self.add_ws(after_val, loop_end);
                    }
                }
            }
            other => {
                return Err(GrammarError::InvalidSchema(format!(
                    "unsupported JSON schema type `{other}`"
                )));
            }
        }
        Ok(())
    }

    fn eps_closure(&self, seeds: &[usize]) -> Vec<usize> {
        let mut vis = vec![false; self.states.len()];
        let mut stack: Vec<usize> = seeds.to_vec();
        for &s in seeds {
            vis[s] = true;
        }
        while let Some(u) = stack.pop() {
            for &v in &self.states[u].eps {
                if !vis[v] {
                    vis[v] = true;
                    stack.push(v);
                }
            }
        }
        let mut out: Vec<usize> = vis
            .into_iter()
            .enumerate()
            .filter_map(|(i, b)| b.then_some(i))
            .collect();
        out.sort_unstable();
        out
    }

    fn determinize(self, start: usize, accept: usize) -> Result<SchemaDfa, GrammarError> {
        let s0 = self.eps_closure(&[start]);
        let mut set_to_id: AHashMap<Vec<usize>, u16> = AHashMap::new();
        set_to_id.insert(s0.clone(), 0);
        let mut queue = VecDeque::new();
        queue.push_back((s0, 0u16));

        let mut trans: Vec<[u16; 256]> = Vec::new();
        let mut accepting: Vec<bool> = Vec::new();

        while let Some((nfa_set, dfa_id)) = queue.pop_front() {
            while trans.len() <= dfa_id as usize {
                trans.push([INVALID_STATE; 256]);
                accepting.push(false);
            }
            accepting[dfa_id as usize] = nfa_set.binary_search(&accept).is_ok();

            for b in 0u8..=255 {
                let mut next_seeds = Vec::new();
                for &u in &nfa_set {
                    for &(lo, hi, to) in &self.states[u].edges {
                        if b >= lo && b <= hi {
                            next_seeds.push(to);
                        }
                    }
                }
                if next_seeds.is_empty() {
                    continue;
                }
                let next_closure = self.eps_closure(&next_seeds);
                let target_id = if let Some(&id) = set_to_id.get(&next_closure) {
                    id
                } else {
                    if set_to_id.len() >= MAX_DFA_STATES {
                        return Err(GrammarError::StateExplosion);
                    }
                    let id = set_to_id.len() as u16;
                    set_to_id.insert(next_closure.clone(), id);
                    queue.push_back((next_closure, id));
                    id
                };
                trans[dfa_id as usize][b as usize] = target_id;
            }
        }

        Ok(SchemaDfa { trans, accepting })
    }
}

/// Byte-level compiled JSON Schema / structured tool-call DFA.
#[derive(Clone)]
pub struct SchemaDfa {
    trans: Vec<[u16; 256]>,
    accepting: Vec<bool>,
}

impl SchemaDfa {
    pub fn from_json_schema(schema: &Value) -> Result<Self, GrammarError> {
        let mut nfa = NfaBuilder::new();
        let start = nfa.new_state();
        let ws_start = nfa.new_state();
        let ws_end = nfa.new_state();
        let accept = nfa.new_state();
        nfa.add_ws(start, ws_start);
        nfa.build_schema_value(schema, ws_start, ws_end, 0)?;
        nfa.add_ws(ws_end, accept);
        nfa.determinize(start, accept)
    }

    pub fn compact_v1_schema() -> Result<Self, GrammarError> {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "thought": { "type": "string" },
                "tool": { "type": "string" },
                "args": { "type": "object" }
            },
            "required": ["thought", "tool", "args"]
        });
        Self::from_json_schema(&schema)
    }

    pub fn num_states(&self) -> usize {
        self.trans.len()
    }

    #[inline]
    pub fn step_byte(&self, state: u16, b: u8) -> u16 {
        self.trans
            .get(state as usize)
            .map_or(INVALID_STATE, |row| row[b as usize])
    }

    pub fn advance_bytes(&self, mut state: u16, bytes: &[u8]) -> u16 {
        for &b in bytes {
            state = self.step_byte(state, b);
            if state == INVALID_STATE {
                return INVALID_STATE;
            }
        }
        state
    }

    #[inline]
    pub fn is_accepting(&self, state: u16) -> bool {
        self.accepting.get(state as usize).copied().unwrap_or(false)
    }

    pub fn accepts_str(&self, s: &str) -> bool {
        let st = self.advance_bytes(0, s.as_bytes());
        self.is_accepting(st)
    }
}

pub struct VocabBytes {
    bytes_per_tok: Vec<Vec<u8>>,
    pub eos_id: u32,
    pub eos_ids: Vec<u32>,
}

impl VocabBytes {
    pub fn from_tokenizer(tok: &BpeTokenizer) -> Self {
        let n = tok.vocab_size();
        let mut bytes_per_tok = Vec::with_capacity(n);
        for id in 0..n {
            bytes_per_tok.push(tok.decode_token_bytes(id as u32));
        }
        Self {
            bytes_per_tok,
            eos_id: tok.eos_token_id,
            eos_ids: tok.eos_token_ids.clone(),
        }
    }

    #[inline]
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.bytes_per_tok
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

pub struct CompiledGrammar {
    dfa: SchemaDfa,
    state: u16,
    mask_cache: AHashMap<u16, Vec<u64>>,
}

impl CompiledGrammar {
    pub fn new(dfa: SchemaDfa) -> Self {
        Self {
            dfa,
            state: 0,
            mask_cache: AHashMap::new(),
        }
    }

    pub fn state(&self) -> u16 {
        self.state
    }

    pub fn set_state(&mut self, state: u16) {
        self.state = state;
    }

    pub fn is_finished(&self) -> bool {
        self.dfa.is_accepting(self.state)
    }

    pub fn advance_token(&mut self, vocab: &VocabBytes, token_id: u32) -> bool {
        if vocab.is_eos(token_id) {
            return self.is_finished();
        }
        let next = self.dfa.advance_bytes(self.state, vocab.token_bytes(token_id));
        if next == INVALID_STATE {
            false
        } else {
            self.state = next;
            true
        }
    }

    pub fn apply_logit_mask(&mut self, vocab: &VocabBytes, logits: &mut [f32]) {
        let n_words = logits.len().div_ceil(64);
        let dfa = &self.dfa;
        let state = self.state;
        let bits = self.mask_cache.entry(state).or_insert_with(|| {
            let mut bm = vec![0u64; n_words];
            for (tid, tok_b) in vocab.bytes_per_tok.iter().enumerate() {
                let allow = if vocab.is_eos(tid as u32) {
                    dfa.is_accepting(state)
                } else if tok_b.is_empty() {
                    false
                } else {
                    dfa.advance_bytes(state, tok_b) != INVALID_STATE
                };
                if allow {
                    bm[tid >> 6] |= 1u64 << (tid & 63);
                }
            }
            bm
        });

        for (w_idx, chunk) in logits.chunks_mut(64).enumerate() {
            let mask = bits[w_idx];
            if mask == u64::MAX {
                continue;
            }
            if mask == 0 {
                chunk.fill(f32::NEG_INFINITY);
                continue;
            }
            for (bit, val) in chunk.iter_mut().enumerate() {
                if ((mask >> bit) & 1) == 0 {
                    *val = f32::NEG_INFINITY;
                }
            }
        }
    }
}
