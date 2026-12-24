use crate::pool::PinnedPool;
use airig_gguf::{
    DeepSeekV41HyperParams, GgufError, GgufModelSet, QuantType, Qwen4ExpHyperParams,
    TensorRef, quant,
};
use std::cell::UnsafeCell;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering, fence};

const PLE_CACHE_SLOTS: usize = 1 << 20; // 1M slots (~72–136 MiB raw quantized rows)
const MAX_PLE_ROW_BYTES: usize = 512;

/// Exact Qwen4Exp PLE 3-gram hash (matching llama-master qwen4exp.cpp).
/// When `hp.compact_to_orig` is populated (vocabulary-carved models), maps compact token IDs back to
/// original token IDs before multiplicative-XOR hashing so 2-gram and 3-gram row addresses stay bit-identical.
/// Returns `[n_tokens * n_heads]` row indices into Shard 2 `per_layer_token_embd.weight`.
pub fn compute_ple_indices(hp: &Qwen4ExpHyperParams, tokens: &[u32], history_prefix: &[u32]) -> Vec<u32> {
    let n_gram = hp.ple_ngram_size;
    let per_gram = hp.ple_heads_per_ngram;
    if n_gram < 2 || per_gram == 0 || tokens.is_empty() {
        return Vec::new();
    }
    let n_heads = (n_gram - 1) * per_gram;
    let eos = hp.ple_eos_token_id;
    let mults = &hp.ple_layer_multipliers;
    let vocab_sizes = &hp.ple_head_vocab_sizes;
    let offsets = &hp.ple_head_offsets;
    let remap = &hp.compact_to_orig;

    #[inline]
    fn to_orig(remap: &[u32], tok: u32) -> u32 {
        if remap.is_empty() {
            tok
        } else {
            remap.get(tok as usize).copied().unwrap_or(tok)
        }
    }

    let mut out = vec![0u32; tokens.len() * n_heads];
    let mut ctx = vec![0u64; n_gram];

    for i in 0..tokens.len() {
        ctx[0] = to_orig(remap, tokens[i]) as u64;
        let mut cut = false;
        for s in 1..n_gram {
            let pred = if cut {
                eos
            } else if i >= s {
                to_orig(remap, tokens[i - s])
            } else {
                let hist_back = s - i;
                if hist_back <= history_prefix.len() {
                    to_orig(remap, history_prefix[history_prefix.len() - hist_back])
                } else {
                    cut = true;
                    eos
                }
            };
            if pred == eos {
                cut = true;
            }
            ctx[s] = if cut { eos as u64 } else { pred as u64 };
        }

        for n in 2..=n_gram {
            let mut mixed = ctx[0].wrapping_mul(mults[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(mults[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                let row = mixed % vocab_sizes[h_i] + offsets[h_i];
                out[i * n_heads + h_i] = row as u32;
            }
        }
    }
    out
}

/// Exact DeepSeek-V4.1 Engram n-gram hash matching `llama_model_deepseek41::engram_hash`.
/// Returns `[tokens.len() * hp.ple_cols_per_layer()]` row indices into `per_layer_token_embd.weight`.
pub fn compute_engram_indices(
    hp: &DeepSeekV41HyperParams,
    ple_layer_idx: usize,
    tokens: &[u32],
    history_prefix: &[u32],
) -> Vec<u32> {
    let n_gram = hp.ple_ngram_size;
    let per_gram = hp.ple_heads_per_ngram;
    let cols_per_layer = hp.ple_cols_per_layer();
    if n_gram < 2 || per_gram == 0 || tokens.is_empty() || cols_per_layer == 0 {
        return Vec::new();
    }
    let mult_base = ple_layer_idx * n_gram;
    let col_base = ple_layer_idx * cols_per_layer;
    let pad = hp
        .engram_token_map
        .get(hp.engram_pad_token_id as usize)
        .copied()
        .filter(|&v| v >= 0)
        .unwrap_or(hp.engram_pad_token_id) as u64;

    const DSV41_IMAGE_TOKEN_ID: u32 = 129_264;

    #[inline]
    fn map_tok(token_map: &[i32], tok: u32) -> i64 {
        if tok == DSV41_IMAGE_TOKEN_ID {
            return -1;
        }
        token_map
            .get(tok as usize)
            .copied()
            .filter(|&v| v >= 0)
            .map_or(-1, |v| v as i64)
    }

    let mut out = vec![0u32; tokens.len() * cols_per_layer];
    for i in 0..tokens.len() {
        let global_pos = history_prefix.len() + i;
        let m0 = map_tok(&hp.engram_token_map, tokens[i]);
        let mut blocked = m0 < 0;
        let c0 = if blocked { pad } else { m0 as u64 };
        let mut rolling = c0.wrapping_mul(hp.ple_layer_multipliers[mult_base]);

        for s in 1..n_gram {
            let cs = if blocked || global_pos < s {
                blocked = true;
                pad
            } else {
                let p = global_pos - s;
                let raw_tok = if p < history_prefix.len() {
                    history_prefix[p]
                } else {
                    tokens[p - history_prefix.len()]
                };
                let ms = map_tok(&hp.engram_token_map, raw_tok);
                if ms < 0 {
                    blocked = true;
                    pad
                } else {
                    ms as u64
                }
            };
            rolling ^= cs.wrapping_mul(hp.ple_layer_multipliers[mult_base + s]);
            for h in 0..per_gram {
                let col_rel = (s - 1) * per_gram + h;
                let col_global = col_base + col_rel;
                let row =
                    (rolling % hp.ple_head_vocab_sizes[col_global]) + hp.ple_head_offsets[col_global];
                out[i * cols_per_layer + col_rel] = row as u32;
            }
        }
    }
    out
}

/// Fixed-size 1M-slot seqlock direct-mapped hot cache (~90 MiB THP-friendly working set)
/// backed by `POSIX_FADV_RANDOM` `pread64` reads over Shard 2 on misses (or binary-searched Sparse PLE table).
pub struct PleGatherer {
    shard_file: File,
    abs_base_offset: u64,
    quant_type: QuantType,
    row_bytes: usize,
    row_u16s: usize,
    embd_dim: usize,
    n_heads: usize,
    n_rows_total: usize,
    sparse_keys: Option<Vec<u32>>,
    fallback_u16: Vec<u16>,
    // Pack `(tag_u32 << 32) | seq_u32`: `tag = row_idx + 1` (0 = empty), `seq` odd = writer active, even = valid.
    tags: Vec<AtomicU64>,
    data: UnsafeCell<Vec<u16>>, // flattened [PLE_CACHE_SLOTS * row_u16s], seqlock-protected 2-byte aligned
    hits: AtomicU64,
    misses: AtomicU64,
}

unsafe impl Sync for PleGatherer {}

impl PleGatherer {
    pub fn from_gguf(gguf: &GgufModelSet, hp: &Qwen4ExpHyperParams) -> Result<Self, GgufError> {
        let n_heads = (hp.ple_ngram_size.saturating_sub(1)) * hp.ple_heads_per_ngram;
        let (tref, sparse_keys, n_rows_logical) =
            if let Some(sp_ref) = gguf.tensor("per_layer_token_embd.sparse.weight") {
                let keys_ref = gguf.req_tensor("per_layer_token_embd.sparse_keys")?;
                let kb = keys_ref.as_bytes();
                let mut keys = Vec::with_capacity(kb.len() / 4);
                for ch in kb.chunks_exact(4) {
                    keys.push(u32::from_le_bytes(ch.try_into().unwrap()));
                }
                let max_logical = hp
                    .ple_head_offsets
                    .iter()
                    .zip(hp.ple_head_vocab_sizes.iter())
                    .map(|(&o, &v)| (o + v) as usize)
                    .max()
                    .unwrap_or(sp_ref.desc.ne1());
                (sp_ref, Some(keys), max_logical.max(1))
            } else {
                let tr = gguf.req_tensor("per_layer_token_embd.weight")?;
                let nr = tr.desc.ne1();
                (tr, None, nr)
            };

        let shard_file = tref.shard.file().try_clone().map_err(|source| GgufError::Io {
            path: tref.shard.path().to_path_buf(),
            source,
        })?;
        // Disable Linux 128 KiB VFS readahead on the Shard 2 fd so 90-byte PLE misses read a single 4 KiB NVMe page.
        unsafe {
            let _ = libc::posix_fadvise(shard_file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
        }
        let embd_dim = tref.desc.ne0();
        let quant_type = tref.desc.quant;
        let row_bytes = quant_type.row_bytes(embd_dim);
        assert!(
            row_bytes <= MAX_PLE_ROW_BYTES,
            "PLE row_bytes {row_bytes} exceeds MAX_PLE_ROW_BYTES {MAX_PLE_ROW_BYTES}"
        );
        assert_eq!(row_bytes % 2, 0, "PLE row_bytes must be even");
        let row_u16s = row_bytes / 2;

        let fallback_u16 = if let Some(fb_ref) = gguf.tensor("per_layer_token_embd.fallback.weight")
        {
            let raw = fb_ref.as_bytes();
            let mut u = vec![0u16; row_u16s];
            let copy_b = raw.len().min(row_bytes);
            for i in 0..(copy_b / 2) {
                u[i] = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
            }
            u
        } else {
            vec![0u16; row_u16s]
        };

        Self::from_tensor_ref(tref, sparse_keys, n_rows_logical, fallback_u16, n_heads)
    }

    /// Construct a `PleGatherer` backed by DeepSeek-V4.1's `per_layer_token_embd.weight` (`MXFP8`).
    pub fn from_dsv41_gguf(gguf: &GgufModelSet, hp: &DeepSeekV41HyperParams) -> Result<Self, GgufError> {
        let tref = gguf.req_tensor("per_layer_token_embd.weight")?;
        let n_rows_logical = tref.desc.ne1();
        let row_bytes = tref.desc.quant.row_bytes(tref.desc.ne0());
        let fallback_u16 = vec![0u16; row_bytes / 2];
        Self::from_tensor_ref(
            tref,
            None,
            n_rows_logical,
            fallback_u16,
            hp.ple_cols_per_layer(),
        )
    }

    fn from_tensor_ref(
        tref: TensorRef<'_>,
        sparse_keys: Option<Vec<u32>>,
        n_rows_total: usize,
        fallback_u16: Vec<u16>,
        n_heads: usize,
    ) -> Result<Self, GgufError> {
        let shard_file = tref.shard.file().try_clone().map_err(|source| GgufError::Io {
            path: tref.shard.path().to_path_buf(),
            source,
        })?;
        unsafe {
            let _ = libc::posix_fadvise(shard_file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
        }
        let embd_dim = tref.desc.ne0();
        let quant_type = tref.desc.quant;
        let row_bytes = quant_type.row_bytes(embd_dim);
        assert!(
            row_bytes <= MAX_PLE_ROW_BYTES,
            "PLE row_bytes {row_bytes} exceeds MAX_PLE_ROW_BYTES {MAX_PLE_ROW_BYTES}"
        );
        assert_eq!(row_bytes % 2, 0, "PLE row_bytes must be even");
        let row_u16s = row_bytes / 2;

        let mut tags = Vec::with_capacity(PLE_CACHE_SLOTS);
        for _ in 0..PLE_CACHE_SLOTS {
            tags.push(AtomicU64::new(0));
        }

        Ok(Self {
            shard_file,
            abs_base_offset: tref.desc.abs_offset as u64,
            quant_type,
            row_bytes,
            row_u16s,
            embd_dim,
            n_heads,
            n_rows_total,
            sparse_keys,
            fallback_u16,
            tags,
            data: UnsafeCell::new(vec![0u16; PLE_CACHE_SLOTS * row_u16s]),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    pub fn gather_token_engram_f32_into(
        &self,
        hp: &DeepSeekV41HyperParams,
        ple_layer_idx: usize,
        tokens: &[u32],
        history_prefix: &[u32],
        pool: &PinnedPool,
        out: &mut [f32],
    ) {
        const DSV41_IMAGE_TOKEN_ID: u32 = 129_264;
        let idx = compute_engram_indices(hp, ple_layer_idx, tokens, history_prefix);
        self.gather_f32(&idx, pool, out);
        if tokens.contains(&DSV41_IMAGE_TOKEN_ID) {
            let cols_dim = hp.ple_cols_per_layer() * self.embd_dim;
            for (i, &tok) in tokens.iter().enumerate() {
                if tok == DSV41_IMAGE_TOKEN_ID {
                    out[i * cols_dim..(i + 1) * cols_dim].fill(0.0);
                }
            }
        }
    }

    pub fn gather_token_engram_f32(
        &self,
        hp: &DeepSeekV41HyperParams,
        ple_layer_idx: usize,
        tokens: &[u32],
        history_prefix: &[u32],
        pool: &PinnedPool,
    ) -> Vec<f32> {
        let cols_dim = hp.ple_cols_per_layer() * self.embd_dim;
        let mut out = vec![0.0f32; tokens.len() * cols_dim];
        self.gather_token_engram_f32_into(hp, ple_layer_idx, tokens, history_prefix, pool, &mut out);
        out
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    #[cfg(target_os = "linux")]
    fn advise_uncached_willneed(&self, row_indices: &[u32]) {
        let fd = self.shard_file.as_raw_fd();
        let row_len = self.row_bytes as libc::off_t;
        for &ri in row_indices {
            let row_idx = ri as usize;
            if row_idx >= self.n_rows_total {
                continue;
            }
            let slot = row_idx & (PLE_CACHE_SLOTS - 1);
            let desired_tag = ri.wrapping_add(1);
            let cur = self.tags[slot].load(Ordering::Relaxed);
            if (cur & 1) == 0 && ((cur >> 32) as u32) == desired_tag {
                continue;
            }
            let phys_row_opt = if let Some(ref keys) = self.sparse_keys {
                keys.binary_search(&ri).ok()
            } else {
                Some(row_idx)
            };
            if let Some(phys_row) = phys_row_opt {
                let file_off =
                    (self.abs_base_offset + (phys_row as u64) * (self.row_bytes as u64))
                        as libc::off_t;
                unsafe {
                    libc::posix_fadvise(fd, file_off, row_len, libc::POSIX_FADV_WILLNEED);
                }
            }
        }
    }

    /// Gather and dequantize all PLE head rows into `[n_tokens, n_heads * embd_dim]` f32 (`2560` per token).
    pub fn gather_f32(&self, row_indices: &[u32], pool: &PinnedPool, out: &mut [f32]) {
        let n_rows = row_indices.len();
        assert_eq!(out.len(), n_rows * self.embd_dim);
        if n_rows == 0 {
            return;
        }

        let out_addr = out.as_mut_ptr() as usize;
        let embd_dim = self.embd_dim;
        let row_bytes = self.row_bytes;

        // Fast single-core inline path when `n_rows <= 192` (`nt <= 8` across 24-head Engram) and ALL rows hit the L3 seqlock cache,
        // avoiding a 7-worker `SeqCst` epoch wakeup while ensuring partial cache hits parallelize NVMe preads across `pool`.
        if n_rows <= 192 {
            let all_cached = row_indices.iter().all(|&ri| {
                let slot = (ri as usize) & (PLE_CACHE_SLOTS - 1);
                let tag = ri.wrapping_add(1);
                let c = self.tags[slot].load(Ordering::Relaxed);
                (c & 1) == 0 && ((c >> 32) as u32) == tag
            });
            if all_cached {
                let mut local_hits = 0u64;
                let mut local_misses = 0u64;
                let mut raw_u16 = [0u16; MAX_PLE_ROW_BYTES / 2];
                for (i, &ri) in row_indices.iter().enumerate() {
                    let row_idx = ri as usize;
                    assert!(row_idx < self.n_rows_total, "PLE row {row_idx} out of range");
                    let raw_u16_slice = &mut raw_u16[..self.row_u16s];
                    if self.read_row_cached(row_idx, raw_u16_slice) {
                        local_hits += 1;
                    } else {
                        local_misses += 1;
                    }
                    let raw_bytes = unsafe {
                        std::slice::from_raw_parts(raw_u16_slice.as_ptr() as *const u8, row_bytes)
                    };
                    quant::dequantize_row(
                        self.quant_type,
                        raw_bytes,
                        &mut out[i * embd_dim..(i + 1) * embd_dim],
                    );
                }
                if local_hits > 0 {
                    self.hits.fetch_add(local_hits, Ordering::Relaxed);
                }
                if local_misses > 0 {
                    self.misses.fetch_add(local_misses, Ordering::Relaxed);
                }
                return;
            }
        }

        #[cfg(target_os = "linux")]
        self.advise_uncached_willneed(row_indices);

        let n_chunks = (pool.num_workers() + 1).min(n_rows);
        let chunk_size = n_rows.div_ceil(n_chunks);

        let quant_type = self.quant_type;
        pool.dispatch(n_chunks, |chunk_idx| {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(n_rows);
            let mut local_hits = 0u64;
            let mut local_misses = 0u64;
            let mut raw_u16 = [0u16; MAX_PLE_ROW_BYTES / 2];
            for i in start..end {
                let row_idx = row_indices[i] as usize;
                assert!(row_idx < self.n_rows_total, "PLE row {row_idx} out of range");
                let raw_u16_slice = &mut raw_u16[..self.row_u16s];
                if self.read_row_cached(row_idx, raw_u16_slice) {
                    local_hits += 1;
                } else {
                    local_misses += 1;
                }
                let raw_bytes = unsafe {
                    std::slice::from_raw_parts(raw_u16_slice.as_ptr() as *const u8, row_bytes)
                };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (out_addr as *mut f32).add(i * embd_dim),
                        embd_dim,
                    )
                };
                quant::dequantize_row(quant_type, raw_bytes, dst);
            }
            if local_hits > 0 {
                self.hits.fetch_add(local_hits, Ordering::Relaxed);
            }
            if local_misses > 0 {
                self.misses.fetch_add(local_misses, Ordering::Relaxed);
            }
        });
    }

    /// Populate the L3 seqlock cache for `row_indices` across `pool` without dequantizing to f32,
    /// allowing Engram/PLE NVMe reads to run asynchronously ahead of trunk layers.
    pub fn prefetch_rows(&self, row_indices: &[u32], pool: &PinnedPool) {
        let n_rows = row_indices.len();
        if n_rows == 0 {
            return;
        }
        let n_chunks = (pool.num_workers() + 1).min(n_rows);
        let chunk_size = n_rows.div_ceil(n_chunks);
        pool.dispatch(n_chunks, |chunk_idx| {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(n_rows);
            let mut raw_u16 = [0u16; MAX_PLE_ROW_BYTES / 2];
            for &ri in &row_indices[start..end] {
                let row_idx = ri as usize;
                if row_idx >= self.n_rows_total {
                    continue;
                }
                let slot = row_idx & (PLE_CACHE_SLOTS - 1);
                let desired_tag = ri.wrapping_add(1);
                let cur = self.tags[slot].load(Ordering::Relaxed);
                if (cur & 1) == 0 && ((cur >> 32) as u32) == desired_tag {
                    continue;
                }
                let _ = self.read_row_cached(row_idx, &mut raw_u16[..self.row_u16s]);
            }
        });
    }

    /// Single-threaded L3 cache prefetch for `row_indices` without spawning/waking a `PinnedPool`
    /// so background I/O threads never spin-contend with SMT siblings of physical AVX-512 workers.
    pub fn prefetch_rows_serial(&self, row_indices: &[u32]) {
        if row_indices.is_empty() {
            return;
        }
        #[cfg(target_os = "linux")]
        self.advise_uncached_willneed(row_indices);
        let mut raw_u16 = [0u16; MAX_PLE_ROW_BYTES / 2];
        for &ri in row_indices {
            let row_idx = ri as usize;
            if row_idx >= self.n_rows_total {
                continue;
            }
            let slot = row_idx & (PLE_CACHE_SLOTS - 1);
            let desired_tag = ri.wrapping_add(1);
            let cur = self.tags[slot].load(Ordering::Relaxed);
            if (cur & 1) == 0 && ((cur >> 32) as u32) == desired_tag {
                continue;
            }
            let _ = self.read_row_cached(row_idx, &mut raw_u16[..self.row_u16s]);
        }
    }

    pub fn gather_token_ple_f32(
        &self,
        hp: &Qwen4ExpHyperParams,
        tokens: &[u32],
        history_prefix: &[u32],
        pool: &PinnedPool,
    ) -> Vec<f32> {
        let idx = compute_ple_indices(hp, tokens, history_prefix);
        let mut out = vec![0.0f32; idx.len() * self.embd_dim];
        self.gather_f32(&idx, pool, &mut out);
        out
    }

    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    pub fn embd_dim(&self) -> usize {
        self.embd_dim
    }

    #[inline]
    fn read_row_cached(&self, row_idx: usize, dst: &mut [u16]) -> bool {
        let slot = row_idx & (PLE_CACHE_SLOTS - 1);
        let desired_tag = (row_idx as u32) + 1;

        // Zero-write seqlock hit fast path: keeps `tags[slot]` in Shared L3 state across cores.
        let cur = self.tags[slot].load(Ordering::Acquire);
        if (cur & 1) == 0 && ((cur >> 32) as u32) == desired_tag {
            let off = slot * self.row_u16s;
            unsafe {
                let base = (*self.data.get()).as_ptr().add(off);
                for (k, d) in dst.iter_mut().enumerate() {
                    *d = std::ptr::read_volatile(base.add(k));
                }
            }
            fence(Ordering::Acquire);
            if self.tags[slot].load(Ordering::Relaxed) == cur {
                return true;
            }
        }

        // Cache miss: resolve physical row (1:1 for dense Shard 2, binary search for Sparse PLE).
        let phys_row_opt = if let Some(ref keys) = self.sparse_keys {
            keys.binary_search(&(row_idx as u32)).ok()
        } else {
            Some(row_idx)
        };
        if let Some(phys_row) = phys_row_opt {
            let file_off = self.abs_base_offset + (phys_row as u64) * (self.row_bytes as u64);
            let dst_bytes = unsafe {
                std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, self.row_bytes)
            };
            self.shard_file
                .read_exact_at(dst_bytes, file_off)
                .expect("pread64 PLE row from Shard 2");
        } else {
            dst.copy_from_slice(&self.fallback_u16);
        }

        let cur = self.tags[slot].load(Ordering::Relaxed);
        if (cur & 1) == 0 {
            let odd_seq = ((cur as u32).wrapping_add(1)) | 1;
            if self.tags[slot]
                .compare_exchange(cur, odd_seq as u64, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                fence(Ordering::Release);
                let off = slot * self.row_u16s;
                unsafe {
                    let base = (*self.data.get()).as_mut_ptr().add(off);
                    for (k, &v) in dst.iter().enumerate() {
                        std::ptr::write_volatile(base.add(k), v);
                    }
                }
                let even_seq = odd_seq.wrapping_add(1) & !1;
                let published = ((desired_tag as u64) << 32) | (even_seq as u64);
                self.tags[slot].store(published, Ordering::Release);
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsv41_engram_masks_image_placeholder_as_dead_sentinel() {
        let mut token_map = vec![0i32; 130_000];
        token_map[10] = 7;
        token_map[20] = 11;
        token_map[129_264] = 999; // even if token_map had non-negative entry, 129264 must be masked as DEAD (-1)!
        let hp = DeepSeekV41HyperParams {
            n_layer: 40,
            n_ctx_train: 131072,
            n_embd: 5120,
            n_embd_hc_out: 20480,
            n_head: 80,
            n_head_kv: 1,
            n_ff_exp: 1280,
            n_expert: 384,
            n_expert_used: 10,
            n_expert_shared: 1,
            expert_gating_func: 3,
            expert_weights_scale: 1.0,
            expert_weights_norm: true,
            swiglu_clamp_exp: vec![10.0; 40],
            swiglu_clamp_shexp: vec![10.0; 40],
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            key_length: 512,
            value_length: 512,
            rope_dim: 64,
            rope_freq_base: 10000.0,
            rope_freq_base_compress: 10000.0,
            rope_yarn_scale: 1.0,
            rope_yarn_orig_ctx: 65536,
            rope_yarn_beta_fast: 32.0,
            rope_yarn_beta_slow: 1.0,
            rms_norm_eps: 1e-6,
            sliding_window: 128,
            attn_out_groups: 4,
            attn_out_lora_rank: 512,
            index_head_count: 32,
            index_key_length: 128,
            index_top_k: 512,
            index_source_layers: vec![2, 8, 14, 20],
            index_cand_source_layer: Some(2),
            index_cand_top_k_blocks: 32,
            index_cand_block_size: 16,
            kv_source_layers: vec![2, 8, 14, 20],
            compress_ratios: vec![2, 2, 2, 1],
            hc_count: 4,
            hc_sinkhorn_iters: 4,
            hc_eps: 1e-6,
            kv_src_of_layer: vec![0; 40],
            topk_src_of_layer: vec![None; 40],
            ple_layers: vec![1, 15],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_head_dim: 256,
            ple_layer_multipliers: vec![1315423911, 2654435761, 2246822519, 3266489917, 668265263, 374761393],
            ple_head_offsets: vec![0, 1000, 2000, 3000, 4000, 5000, 6000, 7000],
            ple_head_vocab_sizes: vec![997; 8],
            engram_vocab_size: 130_000,
            engram_pad_token_id: 2,
            engram_compressed_vocab_size: 65536,
            engram_token_map: token_map,
            dspark_noise_token_id: 129_265,
        };

        // Comparing token 20 preceded by `<｜deepseek_image｜>` (129264) vs an explicit out-of-range dead token:
        // both must yield identical dead-masked n-gram indices for token 20!
        let idx_with_img = compute_engram_indices(&hp, 0, &[10, 129_264, 20], &[]);
        let idx_with_dead = compute_engram_indices(&hp, 0, &[10, u32::MAX, 20], &[]);
        assert_eq!(idx_with_img, idx_with_dead);
    }
}
