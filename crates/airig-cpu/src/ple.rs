use crate::pool::PinnedPool;
use airig_gguf::{GgufError, GgufModelSet, QuantType, Qwen4ExpHyperParams, quant};
use std::cell::UnsafeCell;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicU64, Ordering};

const PLE_CACHE_SLOTS: usize = 1 << 20; // 1M slots (~96 MiB raw IQ4_NL rows)
const ROW_BYTES_IQ4_NL_160: usize = 90; // 160 / 32 * 18

/// Exact Qwen4Exp PLE 3-gram hash (matching llama-master qwen4exp.cpp).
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

    let mut out = vec![0u32; tokens.len() * n_heads];
    let mut ctx = vec![0u64; n_gram];

    for i in 0..tokens.len() {
        ctx[0] = tokens[i] as u64;
        let mut cut = false;
        for s in 1..n_gram {
            let pred = if cut {
                eos
            } else if i >= s {
                tokens[i - s]
            } else {
                let hist_back = s - i;
                if hist_back <= history_prefix.len() {
                    history_prefix[history_prefix.len() - hist_back]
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

/// Fixed-size 1M-slot lock-free direct-mapped cache backed by parallel `pread64` (and zero-copy fallback).
pub struct PleGatherer {
    shard_file: File,
    abs_base_offset: u64,
    row_bytes: usize,
    embd_dim: usize,
    n_heads: usize,
    n_rows_total: usize,
    // Pack tag = (row_idx + 1) so 0 means empty, plus 1-slot spinlock via MSB bit (63)
    tags: Vec<AtomicU64>,
    data: UnsafeCell<Vec<u8>>, // flattened [PLE_CACHE_SLOTS * row_bytes], guarded per-slot by tags MSB
    hits: AtomicU64,
    misses: AtomicU64,
}

unsafe impl Sync for PleGatherer {}

impl PleGatherer {
    pub fn from_gguf(gguf: &GgufModelSet, hp: &Qwen4ExpHyperParams) -> Result<Self, GgufError> {
        let tref = gguf.req_tensor("per_layer_token_embd.weight")?;
        let shard_file = tref.shard.file().try_clone().map_err(|source| GgufError::Io {
            path: tref.shard.path().to_path_buf(),
            source,
        })?;
        let embd_dim = tref.desc.ne0();
        let n_rows_total = tref.desc.ne1();
        let row_bytes = tref.desc.quant.row_bytes(embd_dim);
        debug_assert_eq!(row_bytes, ROW_BYTES_IQ4_NL_160);
        let n_heads = (hp.ple_ngram_size.saturating_sub(1)) * hp.ple_heads_per_ngram;

        let mut tags = Vec::with_capacity(PLE_CACHE_SLOTS);
        for _ in 0..PLE_CACHE_SLOTS {
            tags.push(AtomicU64::new(0));
        }

        Ok(Self {
            shard_file,
            abs_base_offset: tref.desc.abs_offset as u64,
            row_bytes,
            embd_dim,
            n_heads,
            n_rows_total,
            tags,
            data: UnsafeCell::new(vec![0u8; PLE_CACHE_SLOTS * row_bytes]),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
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

        pool.dispatch(n_rows, |i| {
            let row_idx = row_indices[i] as usize;
            assert!(row_idx < self.n_rows_total, "PLE row {row_idx} out of range");
            let mut raw = [0u8; ROW_BYTES_IQ4_NL_160];
            let raw_slice = &mut raw[..row_bytes];
            self.read_row_cached(row_idx, raw_slice);
            let dst = unsafe {
                std::slice::from_raw_parts_mut((out_addr as *mut f32).add(i * embd_dim), embd_dim)
            };
            quant::dequantize_row(QuantType::IQ4_NL, raw_slice, dst);
        });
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

    fn read_row_cached(&self, row_idx: usize, dst: &mut [u8]) {
        let slot = row_idx & (PLE_CACHE_SLOTS - 1);
        let desired_tag = (row_idx as u64) + 1;
        let lock_bit = 1u64 << 63;

        loop {
            let cur = self.tags[slot].load(Ordering::Acquire);
            if (cur & lock_bit) != 0 {
                std::hint::spin_loop();
                continue;
            }
            if cur == desired_tag {
                // Acquire lock briefly for torn-free read on concurrent overwrite.
                if self.tags[slot]
                    .compare_exchange_weak(cur, cur | lock_bit, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    let off = slot * self.row_bytes;
                    unsafe {
                        let ptr = (*self.data.get()).as_ptr().add(off);
                        std::ptr::copy_nonoverlapping(ptr, dst.as_mut_ptr(), self.row_bytes);
                    }
                    self.tags[slot].store(desired_tag, Ordering::Release);
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                continue;
            }

            // Cache miss: pread64 before claiming slot so IO never stalls readers holding lock.
            let file_off = self.abs_base_offset + (row_idx as u64) * (self.row_bytes as u64);
            self.shard_file
                .read_exact_at(dst, file_off)
                .expect("pread64 PLE row from Shard 2");
            self.misses.fetch_add(1, Ordering::Relaxed);

            if self.tags[slot]
                .compare_exchange(cur, cur | lock_bit, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                let off = slot * self.row_bytes;
                unsafe {
                    let ptr = (*self.data.get()).as_mut_ptr().add(off);
                    std::ptr::copy_nonoverlapping(dst.as_ptr(), ptr, self.row_bytes);
                }
                self.tags[slot].store(desired_tag, Ordering::Release);
            }
            return;
        }
    }
}
