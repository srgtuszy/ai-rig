use ahash::AHashMap;

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub chunk_size: usize,
    pub max_batch_seqs: usize,
    pub page_size: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            chunk_size: 512,
            max_batch_seqs: 8,
            page_size: 16,
        }
    }
}

/// Fast suffix draft cache predicting next up to `k` tokens from recent context suffix (zero extra weights).
pub struct SuffixDraftCache {
    map4: AHashMap<[u32; 4], Vec<u32>>,
    map2: AHashMap<[u32; 2], Vec<u32>>,
}

impl SuffixDraftCache {
    pub fn new() -> Self {
        Self {
            map4: AHashMap::new(),
            map2: AHashMap::new(),
        }
    }

    pub fn ingest(&mut self, tokens: &[u32], draft_len: usize) {
        for i in 0..tokens.len().saturating_sub(4) {
            let key: [u32; 4] = tokens[i..i + 4].try_into().unwrap();
            let end = (i + 4 + draft_len).min(tokens.len());
            self.map4.insert(key, tokens[i + 4..end].to_vec());
        }
        for i in 0..tokens.len().saturating_sub(2) {
            let key: [u32; 2] = tokens[i..i + 2].try_into().unwrap();
            let end = (i + 2 + draft_len).min(tokens.len());
            self.map2.insert(key, tokens[i + 2..end].to_vec());
        }
    }

    pub fn speculate(&self, ctx: &[u32]) -> &[u32] {
        if ctx.len() >= 4 {
            let k4: [u32; 4] = ctx[ctx.len() - 4..].try_into().unwrap();
            if let Some(v) = self.map4.get(&k4) {
                return v.as_slice();
            }
        }
        if ctx.len() >= 2 {
            let k2: [u32; 2] = ctx[ctx.len() - 2..].try_into().unwrap();
            if let Some(v) = self.map2.get(&k2) {
                return v.as_slice();
            }
        }
        &[]
    }
}

impl Default for SuffixDraftCache {
    fn default() -> Self {
        Self::new()
    }
}
