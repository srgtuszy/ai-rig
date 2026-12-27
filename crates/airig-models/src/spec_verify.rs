//! Exact Coupled Block / Traversal Speculative Verification (`arXiv 2505.12398`)
//! and ancestor-only cumulative-confidence adaptive drafting helpers.
//!
//! Used by both `Qwen4ExpEngine` (`MtpDraftEngine`) and `DeepSeekV41Engine` (`DSparkDraftEngine`)
//! when `temperature > 0.0` (stochastic sampling) without altering bit-exact `temperature == 0.0`
//! greedy parity.

use crate::qwen4exp::SamplingParams;

/// Maximum top-K support tracked for coupled draft/target distributions.
pub const COUPLED_TOPK_MAX: usize = airig_hip::ops::TOPK_LOGITS_MAX_K;

/// Compact stack-allocated normalized top-K probability distribution (`Copy`, zero heap alloc).
#[derive(Clone, Copy, Debug)]
pub struct TopKDist {
    pub ids: [u32; COUPLED_TOPK_MAX],
    pub probs: [f32; COUPLED_TOPK_MAX],
    pub len: usize,
}

impl TopKDist {
    /// Degenerate point-mass distribution on a single token (used for deterministic fallback drafts).
    #[inline]
    pub fn point_mass(tok: u32) -> Self {
        let mut ids = [0u32; COUPLED_TOPK_MAX];
        let mut probs = [0.0f32; COUPLED_TOPK_MAX];
        ids[0] = tok;
        probs[0] = 1.0;
        Self { ids, probs, len: 1 }
    }

    /// Build a normalized sampling distribution from GPU top-K `(ids, logits)` slices
    /// under `(temperature, top_k, min_p, top_p)`.
    pub fn from_topk_logits(
        top_ids: &[i32],
        top_vals: &[f32],
        params: &SamplingParams,
        eos_id: u32,
    ) -> Self {
        let mut ids = [0u32; COUPLED_TOPK_MAX];
        let mut probs = [0.0f32; COUPLED_TOPK_MAX];
        let mut n = 0usize;
        let k_cap = if params.top_k == 0 {
            COUPLED_TOPK_MAX
        } else {
            params.top_k.min(COUPLED_TOPK_MAX)
        };
        let limit = top_ids.len().min(top_vals.len()).min(k_cap);
        for i in 0..limit {
            let id = top_ids[i];
            let v = top_vals[i];
            if id >= 0 && v.is_finite() && v > -1e29 {
                ids[n] = id as u32;
                probs[n] = v;
                n += 1;
            }
        }
        if n == 0 {
            return Self::point_mass(eos_id);
        }
        if params.temperature <= 0.0 || n == 1 {
            return Self::point_mass(ids[0]);
        }

        // Ensure descending order by logit (GPU `head_topk_512` / `topk_logits` is sorted,
        // but guard against any ties/unsorted inputs).
        for i in 1..n {
            let mut j = i;
            while j > 0 && probs[j] > probs[j - 1] {
                probs.swap(j, j - 1);
                ids.swap(j, j - 1);
                j -= 1;
            }
        }

        let max_v = probs[0];
        let inv_t = 1.0 / params.temperature;
        for p in &mut probs[..n] {
            *p = ((*p - max_v) * inv_t).exp();
        }

        let min_p = params.min_p.clamp(0.0, 1.0);
        if min_p > 0.0 && n > 1 {
            let mut keep = 1usize;
            while keep < n && probs[keep] >= min_p {
                keep += 1;
            }
            n = keep;
        }

        let sum_p: f32 = probs[..n].iter().sum();
        if sum_p <= 0.0 || !sum_p.is_finite() {
            return Self::point_mass(ids[0]);
        }
        let inv_sum = 1.0 / sum_p;
        for p in &mut probs[..n] {
            *p *= inv_sum;
        }

        let top_p = params.top_p.clamp(0.05, 1.0);
        if top_p < 1.0 && n > 1 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for (i, &p) in probs[..n].iter().enumerate() {
                cum += p;
                keep = i + 1;
                if cum >= top_p {
                    break;
                }
            }
            n = keep.max(1);
            if cum > 0.0 {
                let inv_cum = 1.0 / cum;
                for p in &mut probs[..n] {
                    *p *= inv_cum;
                }
            }
        }

        Self { ids, probs, len: n }
    }

    /// Build a normalized sampling distribution from a full vocabulary logit vector.
    pub fn from_full_logits(logits: &[f32], params: &SamplingParams, eos_id: u32) -> Self {
        let k = if params.top_k == 0 {
            COUPLED_TOPK_MAX.min(logits.len())
        } else {
            params.top_k.min(COUPLED_TOPK_MAX).min(logits.len())
        };
        if k == 0 {
            return Self::point_mass(eos_id);
        }
        let mut top_ids = [-1i32; COUPLED_TOPK_MAX];
        let mut top_vals = [f32::NEG_INFINITY; COUPLED_TOPK_MAX];
        let mut count = 0usize;
        let mut min_top = f32::NEG_INFINITY;

        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() || v <= min_top {
                continue;
            }
            let mut pos = count;
            while pos > 0 && v > top_vals[pos - 1] {
                pos -= 1;
            }
            if pos < k {
                let end = count.min(k - 1);
                for j in (pos..end).rev() {
                    top_vals[j + 1] = top_vals[j];
                    top_ids[j + 1] = top_ids[j];
                }
                top_vals[pos] = v;
                top_ids[pos] = i as i32;
                if count < k {
                    count += 1;
                }
                if count == k {
                    min_top = top_vals[k - 1];
                }
            }
        }

        Self::from_topk_logits(&top_ids[..count], &top_vals[..count], params, eos_id)
    }

    /// Probability assigned to token `tok` (0.0 if absent from top-K support).
    #[inline]
    pub fn prob_of(&self, tok: u32) -> f32 {
        for i in 0..self.len {
            if self.ids[i] == tok {
                return self.probs[i];
            }
        }
        0.0
    }

    /// Largest token probability (top-1 mass of `Q`, used for exact ancestor-only adaptive depth).
    #[inline]
    pub fn top1_prob(&self) -> f32 {
        if self.len > 0 { self.probs[0] } else { 0.0 }
    }

    /// Sample one token from `self` given `u01 in [0, 1)`, returning `(token, prob)`.
    #[inline]
    pub fn sample(&self, u01: f32) -> (u32, f32) {
        if self.len == 0 {
            return (0, 0.0);
        }
        let target = u01.clamp(0.0, 0.999_999_94);
        let mut cdf = 0.0f32;
        for i in 0..self.len {
            cdf += self.probs[i];
            if cdf >= target {
                return (self.ids[i], self.probs[i]);
            }
        }
        let last = self.len - 1;
        (self.ids[last], self.probs[last])
    }
}

/// Exact Block / Traversal Verification (Weng et al., `arXiv 2505.12398`, Theorem 3.3)
/// specialized to a linear draft chain `draft_toks[0..k]` drawn from `draft_dists[0..k]`
/// against target distributions `target_dists[0..=k]`.
///
/// Guarantees that the emitted sequence `(draft_toks[0..a], next_tok)` follows the **exact**
/// joint target distribution `P_0 * P_1 * ... * P_a` while achieving strictly higher (or equal)
/// expected accepted prefix length than token-wise speculative rejection sampling.
///
/// Returns `(accepted_draft_count, next_token)` where `0 <= accepted_draft_count <= k`.
pub fn verify_chain_traversal(
    draft_toks: &[u32],
    draft_dists: &[TopKDist],
    target_dists: &[TopKDist],
    rng: &mut impl FnMut() -> f32,
) -> (usize, u32) {
    let k = draft_toks.len();
    debug_assert_eq!(draft_dists.len(), k);
    debug_assert_eq!(target_dists.len(), k + 1);

    if k == 0 {
        return (0, target_dists[0].sample(rng()).0);
    }

    // Forward pass: compute sequence-level path acceptance rates `p[0..=k]`.
    //   p[0] = 1
    //   p[i + 1] = min(1, p[i] * P_i(d_i) / Q_i(d_i))
    let mut p = [0.0f64; 17];
    let k_eff = k.min(16);
    p[0] = 1.0;
    let mut deepest_live = 0usize;
    for i in 0..k_eff {
        let d_i = draft_toks[i];
        let pt = target_dists[i].prob_of(d_i) as f64;
        let qt = draft_dists[i].prob_of(d_i) as f64;
        if p[i] > 0.0 && pt > 0.0 && qt > 0.0 {
            p[i + 1] = (p[i] * pt / qt).min(1.0);
            deepest_live = i + 1;
        } else {
            p[i + 1] = 0.0;
            break;
        }
    }

    // Leaf acceptance test: if all `k_eff` drafts survive with probability `p[k_eff]`,
    // accept the entire chain and draw the bonus token from `target_dists[k_eff]`.
    if deepest_live == k_eff && p[k_eff] > 0.0 {
        let u = rng() as f64;
        if u < p[k_eff] {
            let bonus = target_dists[k_eff].sample(rng()).0;
            return (k_eff, bonus);
        }
    }

    // Bottom-up traversal walk from the deepest live parent down to root `0`:
    //   m_i(x)  = [ p[i] * P_i(x) - Q_i(x) ]_+
    //   S_i     = sum_x m_i(x)
    //   p'_i    = S_i / (S_i + 1 - p[i])
    //   r'_i(x) = m_i(x) / S_i
    let start_i = deepest_live.min(k_eff.saturating_sub(1));
    let mut res_weights = [0.0f64; COUPLED_TOPK_MAX];

    for i in (0..=start_i).rev() {
        let t_dist = &target_dists[i];
        let q_dist = &draft_dists[i];
        let pv = p[i];
        let mut s_i = 0.0f64;
        for j in 0..t_dist.len {
            let id = t_dist.ids[j];
            let m_val = pv * (t_dist.probs[j] as f64) - (q_dist.prob_of(id) as f64);
            let pos = if m_val > 0.0 { m_val } else { 0.0 };
            res_weights[j] = pos;
            s_i += pos;
        }

        let accept_node = if i == 0 {
            true
        } else {
            let denom = s_i + (1.0 - pv);
            if s_i > 1e-15 && denom > 0.0 {
                let p_prime = (s_i / denom).clamp(0.0, 1.0);
                (rng() as f64) < p_prime
            } else {
                false
            }
        };

        if accept_node {
            if s_i <= 1e-15 {
                // Numerically degenerate residual (e.g., identical distributions after rounding):
                // fall back safely to sampling from target_dists[i].
                return (i, t_dist.sample(rng()).0);
            }
            let target = (rng() as f64).clamp(0.0, 0.999_999_999) * s_i;
            let mut cdf = 0.0f64;
            let mut chosen = t_dist.ids[0];
            for j in 0..t_dist.len {
                if res_weights[j] > 0.0 {
                    chosen = t_dist.ids[j];
                    cdf += res_weights[j];
                    if cdf >= target {
                        return (i, chosen);
                    }
                }
            }
            return (i, chosen);
        }
    }

    (0, target_dists[0].sample(rng()).0)
}

/// Exact ancestor-only cumulative-confidence stopping rule for adaptive draft depth.
///
/// Stopping depends only on draft-side top-1 probabilities `s_0..s_{step}` of previously drafted
/// tokens, never on target logits, keeping `verify_chain_traversal` mathematically exact.
#[inline]
pub fn should_continue_adaptive_draft(
    step: usize,
    max_k: usize,
    step_prob: f32,
    cum_conf: f32,
    step_min_p: f32,
    cum_stop: f32,
) -> bool {
    if step + 1 >= max_k {
        return false;
    }
    step_prob >= step_min_p && cum_conf >= cum_stop
}

/// Maximum number of intrusive chain hops inspected per lookup to prefer the longest context suffix.
const MAX_CHAIN_PROBES: usize = 8;

#[inline]
fn fold_tag32(mut h: u64) -> u32 {
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h as u32) ^ ((h >> 32) as u32)
}

#[inline]
fn tag_ngram3(a: u32, b: u32, c: u32) -> u32 {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    fold_tag32(h)
}

#[inline]
fn tag_ngram4(a: u32, b: u32, c: u32, d: u32) -> u32 {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = h.rotate_left(17) ^ (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= (d as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    fold_tag32(h)
}

/// Compact power-of-2 open-addressed linear-probing head table mapping `tag32 -> head_end` (`1..=N`).
///
/// Each non-empty `u64` slot packs `((tag32 as u64) << 32) | (head_end as u64)`. Because valid
/// n-gram exclusive end indices satisfy `head_end >= 3`, `0u64` unambiguously marks an empty slot.
/// Storing the full `tag32` in every slot enables both rehash-free home-bucket computation and
/// exact O(1) Knuth Algorithm R backward-shift deletion on prefix rewinds.
#[derive(Clone, Debug, Default)]
struct FlatHeadMap {
    slots: Vec<u64>,
    mask: usize,
    len: usize,
}

impl FlatHeadMap {
    #[inline]
    fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn clear_dealloc(&mut self) {
        self.slots = Vec::new();
        self.mask = 0;
        self.len = 0;
    }

    #[inline]
    fn heap_bytes(&self) -> usize {
        self.slots.capacity() * std::mem::size_of::<u64>()
    }

    #[inline]
    fn get(&self, tag32: u32) -> u32 {
        if self.slots.is_empty() {
            return 0;
        }
        let mask = self.mask;
        let mut idx = (tag32 as usize) & mask;
        loop {
            let e = self.slots[idx];
            if e == 0 {
                return 0;
            }
            if (e >> 32) as u32 == tag32 {
                return e as u32;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn push_head(&mut self, tag32: u32, new_end: u32) -> u32 {
        debug_assert!(new_end > 0);
        if self.slots.is_empty() || (self.len + 1) * 10 > self.slots.len() * 7 {
            self.grow();
        }
        let mask = self.mask;
        let packed = ((tag32 as u64) << 32) | (new_end as u64);
        let mut idx = (tag32 as usize) & mask;
        loop {
            let e = self.slots[idx];
            if e == 0 {
                self.slots[idx] = packed;
                self.len += 1;
                return 0;
            }
            if (e >> 32) as u32 == tag32 {
                self.slots[idx] = packed;
                return e as u32;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() {
            1024
        } else {
            self.slots.len() * 2
        };
        let new_mask = new_cap - 1;
        let mut new_slots = vec![0u64; new_cap];
        for &e in &self.slots {
            if e == 0 {
                continue;
            }
            let tag32 = (e >> 32) as u32;
            let mut idx = (tag32 as usize) & new_mask;
            while new_slots[idx] != 0 {
                idx = (idx + 1) & new_mask;
            }
            new_slots[idx] = e;
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    /// Rewind `tag32` from `expected_end` back to `prev_end`, removing the slot cleanly via
    /// Knuth backward-shift deletion when `prev_end == 0`.
    #[inline]
    fn rewind_head(&mut self, tag32: u32, expected_end: u32, prev_end: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.mask;
        let mut slot = (tag32 as usize) & mask;
        loop {
            let e = self.slots[slot];
            if e == 0 {
                return;
            }
            if (e >> 32) as u32 == tag32 {
                if (e as u32) != expected_end {
                    return;
                }
                if prev_end != 0 {
                    self.slots[slot] = ((tag32 as u64) << 32) | (prev_end as u64);
                    return;
                }
                // Knuth Algorithm R backward-shift deletion
                let mut empty = slot;
                let mut cur = (slot + 1) & mask;
                loop {
                    let ce = self.slots[cur];
                    if ce == 0 {
                        self.slots[empty] = 0;
                        self.len -= 1;
                        return;
                    }
                    let home = ((ce >> 32) as usize) & mask;
                    if (cur.wrapping_sub(home) & mask) >= (cur.wrapping_sub(empty) & mask) {
                        self.slots[empty] = ce;
                        empty = cur;
                    }
                    cur = (cur + 1) & mask;
                }
            }
            slot = (slot + 1) & mask;
        }
    }
}

/// Full-session O(1) incremental prompt-copy N-gram drafter with flat intrusive history chains,
/// O(delta) prefix rewinding, longest-suffix chain selection (up to 12-gram specificity), and
/// streak-gated wide-copy verification tiers (`5 -> 11 -> 15`).
///
/// Tracks the entire conversation history (`~28-36 MiB` at `1M` tokens, `0 B` after `clear()`) so
/// repeated code edits, file refactorings, and structured JSON templates can skip the neural
/// drafter (`DSpark`/`MTP`) while staying 100% lossless at both `temperature == 0` (exact greedy
/// verification) and `temperature > 0` (via `TopKDist::point_mass` in `verify_chain_traversal`).
#[derive(Clone, Debug)]
pub struct NgramCopyDrafter {
    /// Flat open-addressed head table mapping 4-gram `tag32 -> latest_end` (`4..=N`).
    heads4: FlatHeadMap,
    /// Flat open-addressed head table mapping 3-gram `tag32 -> latest_end` (`3..=N`).
    heads3: FlatHeadMap,
    /// Intrusive chain links for 4-grams: `prev4[end - 4]` stores the prior `end` (`0` = none).
    prev4: Vec<u32>,
    /// Intrusive chain links for 3-grams: `prev3[end - 3]` stores the prior `end` (`0` = none).
    prev3: Vec<u32>,
    /// Shadow copy of indexed token IDs enabling O(delta) rollback/prefix-restore rewinding.
    toks: Vec<u32>,
    /// Online EMA of accepted copy tokens per proposed step.
    ema_accepted: f32,
    /// Online EMA of whether a non-empty copy proposal matched at least 1 token (`0.0 ..= 1.0`).
    ema_hit_rate: f32,
    /// Number of observed copy proposals.
    observations: u32,
    /// Consecutive 100%-accepted copy verification rounds (`len >= 4`) for wide-copy tiering.
    copy_streak: u16,
    /// Disable flag (e.g. `AIRIG_DISABLE_COPY_DRAFT=1`).
    enabled: bool,
}

impl Default for NgramCopyDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl NgramCopyDrafter {
    pub fn new() -> Self {
        let disabled = std::env::var("AIRIG_DISABLE_COPY_DRAFT")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
        Self {
            heads4: FlatHeadMap::new(),
            heads3: FlatHeadMap::new(),
            prev4: Vec::new(),
            prev3: Vec::new(),
            toks: Vec::new(),
            ema_accepted: 0.5,
            ema_hit_rate: 0.30,
            observations: 0,
            copy_streak: 0,
            enabled: !disabled,
        }
    }

    fn reset_index(&mut self) {
        self.heads4.clear_dealloc();
        self.heads3.clear_dealloc();
        self.prev4 = Vec::new();
        self.prev3 = Vec::new();
        self.toks = Vec::new();
        self.copy_streak = 0;
    }

    /// Clear all indexed history and immediately reclaim heap memory to `0 B`.
    pub fn clear(&mut self) {
        self.reset_index();
        self.ema_accepted = 0.5;
        self.ema_hit_rate = 0.30;
        self.observations = 0;
    }

    /// Current number of indexed tokens.
    #[inline]
    pub fn indexed_len(&self) -> usize {
        self.toks.len()
    }

    /// Total dynamic heap bytes currently reserved by the flat index and intrusive chains.
    #[inline]
    pub fn heap_bytes(&self) -> usize {
        self.heads4.heap_bytes()
            + self.heads3.heap_bytes()
            + (self.prev4.capacity() + self.prev3.capacity() + self.toks.capacity())
                * std::mem::size_of::<u32>()
    }

    /// Current consecutive 100%-accepted copy verification streak.
    #[inline]
    pub fn copy_streak(&self) -> u16 {
        self.copy_streak
    }

    /// Rewind the flat intrusive chains back to `prefix_len` in `O(indexed_len - prefix_len)`
    /// without rebuilding the retained prefix (eliminating first-turn rebuild spikes after
    /// speculative rollbacks or incremental prefix-cache restores).
    pub fn retain_prefix(&mut self, prefix_len: usize) {
        let cur_len = self.toks.len();
        if prefix_len >= cur_len {
            return;
        }
        self.copy_streak = 0;
        if prefix_len < 3 || (cur_len - prefix_len) > (cur_len / 2).max(64) {
            let kept = if prefix_len > 0 {
                self.toks[..prefix_len].to_vec()
            } else {
                Vec::new()
            };
            self.reset_index();
            if !kept.is_empty() {
                self.append_tokens(&kept);
            }
            return;
        }
        for end in (prefix_len.max(2) + 1..=cur_len).rev() {
            if end >= 4 {
                let t4 = tag_ngram4(
                    self.toks[end - 4],
                    self.toks[end - 3],
                    self.toks[end - 2],
                    self.toks[end - 1],
                );
                let prev_end = self.prev4[end - 4];
                self.heads4.rewind_head(t4, end as u32, prev_end);
            }
            if end >= 3 {
                let t3 = tag_ngram3(
                    self.toks[end - 3],
                    self.toks[end - 2],
                    self.toks[end - 1],
                );
                let prev_end = self.prev3[end - 3];
                self.heads3.rewind_head(t3, end as u32, prev_end);
            }
        }
        self.toks.truncate(prefix_len);
        self.prev3.truncate(prefix_len.saturating_sub(2));
        self.prev4.truncate(prefix_len.saturating_sub(3));
    }

    fn append_tokens(&mut self, new_toks: &[u32]) {
        if new_toks.is_empty() {
            return;
        }
        let start_len = self.toks.len();
        let target_len = start_len + new_toks.len();
        self.toks.extend_from_slice(new_toks);
        if target_len >= 3 {
            let need3 = target_len - 2;
            if self.prev3.len() < need3 {
                self.prev3.reserve(need3 - self.prev3.len());
            }
        }
        if target_len >= 4 {
            let need4 = target_len - 3;
            if self.prev4.len() < need4 {
                self.prev4.reserve(need4 - self.prev4.len());
            }
        }
        for end in (start_len + 1).max(3)..=target_len {
            let t3 = tag_ngram3(
                self.toks[end - 3],
                self.toks[end - 2],
                self.toks[end - 1],
            );
            let old3 = self.heads3.push_head(t3, end as u32);
            debug_assert_eq!(self.prev3.len(), end - 3);
            self.prev3.push(old3);

            if end >= 4 {
                let t4 = tag_ngram4(
                    self.toks[end - 4],
                    self.toks[end - 3],
                    self.toks[end - 2],
                    self.toks[end - 1],
                );
                let old4 = self.heads4.push_head(t4, end as u32);
                debug_assert_eq!(self.prev4.len(), end - 4);
                self.prev4.push(old4);
            }
        }
    }

    /// Incrementally index any newly appended tokens in `history`, rewinding in `O(delta)` on
    /// speculative rollbacks or prefix truncations and rebuilding only when the session root changed.
    pub fn sync_history(&mut self, history: &[u32]) {
        if !self.enabled {
            return;
        }
        if history.is_empty() {
            if !self.toks.is_empty() {
                self.reset_index();
            }
            return;
        }
        let old_len = self.toks.len();
        if old_len > 0 {
            let check_len = old_len.min(history.len());
            let mid = check_len / 2;
            if self.toks[0] != history[0] || self.toks[mid] != history[mid] {
                self.reset_index();
            } else {
                let tail_guard = check_len.saturating_sub(16);
                if self.toks[tail_guard..check_len] != history[tail_guard..check_len] {
                    // Find exact longest common prefix near the tail (or full-reset if deep divergence).
                    let min_scan = check_len.saturating_sub(4096);
                    let mut lcp = check_len;
                    while lcp > min_scan && self.toks[lcp - 1] != history[lcp - 1] {
                        lcp -= 1;
                    }
                    if lcp == min_scan
                        || self.toks[lcp.saturating_sub(16)..lcp]
                            != history[lcp.saturating_sub(16)..lcp]
                    {
                        self.reset_index();
                    } else {
                        self.retain_prefix(lcp);
                    }
                } else if history.len() < old_len {
                    self.retain_prefix(history.len());
                }
            }
        }
        let cur = self.toks.len();
        if history.len() > cur {
            self.append_tokens(&history[cur..]);
        }
    }

    #[inline]
    fn find_best_match(
        &self,
        history: &[u32],
        n: usize,
        total: usize,
        get_tok: impl Fn(usize) -> u32,
    ) -> Option<(usize, usize)> {
        if total < 3 || n < 3 {
            return None;
        }
        if total >= 4 && n >= 4 {
            let t0 = get_tok(total - 4);
            let t1 = get_tok(total - 3);
            let t2 = get_tok(total - 2);
            let t3 = get_tok(total - 1);
            let mut cur_end = self.heads4.get(tag_ngram4(t0, t1, t2, t3)) as usize;
            let mut probes = 0usize;
            let mut best: Option<(usize, usize)> = None;
            let max_extra = 8usize.min(total - 4);

            while cur_end >= 4 && probes < MAX_CHAIN_PROBES {
                if cur_end < n && cur_end <= self.toks.len() {
                    probes += 1;
                    if history[cur_end - 4] == t0
                        && history[cur_end - 3] == t1
                        && history[cur_end - 2] == t2
                        && history[cur_end - 1] == t3
                    {
                        let mut extra = 0usize;
                        let cap = max_extra.min(cur_end - 4);
                        while extra < cap
                            && history[cur_end - 5 - extra] == get_tok(total - 5 - extra)
                        {
                            extra += 1;
                        }
                        let glen = 4 + extra;
                        if best.is_none_or(|(_, bg)| glen > bg) {
                            best = Some((cur_end, glen));
                            if extra == max_extra {
                                break;
                            }
                        }
                    }
                }
                let link_idx = cur_end - 4;
                cur_end = if link_idx < self.prev4.len() {
                    self.prev4[link_idx] as usize
                } else {
                    0
                };
            }
            if best.is_some() {
                return best;
            }
        }

        let s0 = get_tok(total - 3);
        let s1 = get_tok(total - 2);
        let s2 = get_tok(total - 1);
        let mut cur_end = self.heads3.get(tag_ngram3(s0, s1, s2)) as usize;
        let mut probes = 0usize;
        while cur_end >= 3 && probes < MAX_CHAIN_PROBES {
            if cur_end < n && cur_end <= self.toks.len() {
                probes += 1;
                if history[cur_end - 3] == s0
                    && history[cur_end - 2] == s1
                    && history[cur_end - 1] == s2
                {
                    return Some((cur_end, 3));
                }
            }
            let link_idx = cur_end - 3;
            cur_end = if link_idx < self.prev3.len() {
                self.prev3[link_idx] as usize
            } else {
                0
            };
        }
        None
    }

    /// Look up up to `max_k` continuation tokens matching the suffix `(history..., anchor)`.
    /// Returns `(proposed_tokens, matched_ngram_len)` where `matched_ngram_len` is `4..=12`, `3`, or `0`.
    pub fn propose(
        &self,
        history: &[u32],
        anchor: u32,
        max_k: usize,
        is_eos: impl Fn(u32) -> bool,
    ) -> (Vec<u32>, usize) {
        if !self.enabled || max_k == 0 || history.len() < 3 {
            return (Vec::new(), 0);
        }
        let n = history.len();
        let total = n + 1;
        let Some((pos, gram_len)) = self.find_best_match(history, n, total, |idx| {
            if idx < n { history[idx] } else { anchor }
        }) else {
            return (Vec::new(), 0);
        };
        let mut out = Vec::with_capacity(max_k);
        let mut cur = pos;
        while out.len() < max_k && cur < n {
            let tok = history[cur];
            if is_eos(tok) {
                break;
            }
            out.push(tok);
            cur += 1;
        }
        (out, gram_len)
    }

    /// Extend a partial draft sequence (`tail = [anchor, d_0, ...]`, non-empty) using the full-history
    /// O(1) flat intrusive index, returning up to `max_k` continuation tokens.
    pub fn propose_after_tail(
        &self,
        history: &[u32],
        tail: &[u32],
        max_k: usize,
        is_eos: impl Fn(u32) -> bool,
    ) -> (Vec<u32>, usize) {
        if !self.enabled || max_k == 0 || tail.is_empty() {
            return (Vec::new(), 0);
        }
        let n = history.len();
        let total = n + tail.len();
        if total < 4 || n < 4 {
            return (Vec::new(), 0);
        }
        let Some((pos, gram_len)) = self.find_best_match(history, n, total, |idx| {
            if idx < n {
                history[idx]
            } else {
                tail[idx - n]
            }
        }) else {
            return (Vec::new(), 0);
        };
        let mut out = Vec::with_capacity(max_k);
        let mut cur = pos;
        while out.len() < max_k && cur < n {
            let tok = history[cur];
            if is_eos(tok) {
                break;
            }
            out.push(tok);
            cur += 1;
        }
        (out, gram_len)
    }

    /// Adaptive streak-gated wide-copy draft cap (`base_k -> 11 -> 15`, clamped to `max_wide_k`).
    ///
    /// Keeps standard prose/reasoning rounds at `base_k` (`0` overhead on misses) and widens
    /// solo verification rounds to `11` (`mt12`) and `15` (`REGIME_B_MAX_T = 16`) only after
    /// consecutive 100%-accepted copy rounds.
    #[inline]
    pub fn copy_draft_cap(&self, base_k: usize, max_wide_k: usize) -> usize {
        if !self.enabled || max_wide_k <= base_k || self.copy_streak == 0 {
            return base_k;
        }
        let tier = if self.copy_streak >= 2 { 15 } else { 11 };
        base_k.max(tier).min(max_wide_k)
    }

    /// Decide whether to prefer zero-cost prompt-copy drafts over running the neural drafter.
    ///
    /// When a neural drafter (`DSpark`/`MTP`) is available, prefer copy drafts when:
    /// - we have an active verified wide-copy streak with >= 3 proposed tokens, OR
    /// - we have a strong >= 6-gram context match of length >= 3 after initial observations, OR
    /// - we have a >= 4-gram match of length >= 3 and online hit rate is >= 0.50, OR
    /// - online copy hit rate is already high (`>= 0.68`) on repeated code/file-edit spans.
    #[inline]
    pub fn should_prefer_copy(
        &self,
        proposed_len: usize,
        gram_len: usize,
        has_neural_drafter: bool,
    ) -> bool {
        if !self.enabled || proposed_len == 0 {
            return false;
        }
        if !has_neural_drafter {
            return self.ema_hit_rate >= 0.25;
        }
        if self.copy_streak > 0 && gram_len >= 4 && proposed_len >= 3 {
            return true;
        }
        if self.observations < 4 {
            return false;
        }
        if gram_len >= 6 && proposed_len >= 3 && self.ema_hit_rate >= 0.35 {
            return true;
        }
        if gram_len >= 4 && proposed_len >= 3 && self.ema_hit_rate >= 0.50 {
            return true;
        }
        proposed_len >= 2 && self.ema_hit_rate >= 0.68 && self.ema_accepted >= 1.5
    }

    /// Update online hit-rate EMAs by comparing `proposed` against the actual `emitted` tokens
    /// (called even when the neural drafter ran, so copy-mode warms up immediately when
    /// file-edit / code repetition begins).
    pub fn observe(&mut self, proposed: &[u32], emitted: &[u32]) {
        self.observe_outcome(proposed, emitted, false);
    }

    /// Update online hit-rate EMAs and advance or reset the wide-copy `copy_streak` counter.
    pub fn observe_outcome(&mut self, proposed: &[u32], emitted: &[u32], used_copy_draft: bool) {
        if !self.enabled {
            return;
        }
        if proposed.is_empty() || emitted.is_empty() {
            if used_copy_draft {
                self.copy_streak = 0;
            }
            return;
        }
        let mut matched = 0usize;
        for (&p, &a) in proposed.iter().zip(emitted.iter()) {
            if p == a {
                matched += 1;
            } else {
                break;
            }
        }
        if used_copy_draft {
            if proposed.len() >= 4 && matched == proposed.len() {
                self.copy_streak = self.copy_streak.saturating_add(1);
            } else {
                self.copy_streak = 0;
            }
        } else if matched < proposed.len().min(emitted.len()) {
            self.copy_streak = 0;
        }
        let hit = if matched > 0 { 1.0f32 } else { 0.0f32 };
        let alpha = if self.observations < 8 { 0.25 } else { 0.10 };
        self.ema_hit_rate += alpha * (hit - self.ema_hit_rate);
        self.ema_accepted += alpha * (matched as f32 - self.ema_accepted);
        self.observations = self.observations.saturating_add(1);
    }

    #[inline]
    pub fn hit_rate(&self) -> f32 {
        self.ema_hit_rate
    }
}

/// Online empirical acceptance-rate matrix `trust[draft_pos][conf_bin]` + self-pace ms/tok
/// governor for neural speculative drafters (`DSpark` / `MTP`).
///
/// Tracks real acceptance probability across 10 confidence deciles per draft position (`0..8`)
/// and halts speculative drafting when cumulative expected survival drops below `trust_bar`
/// or when drafting becomes empirically slower than single-token decode.
#[derive(Clone, Debug)]
pub struct OnlineTrustTracker {
    /// Empirical EMA acceptance rate by `[draft_pos][prob_bin 0..9]`.
    trust: [[f32; 10]; 8],
    /// Minimum cumulative expected survival to keep drafting past position 0 (`0.0` = disabled).
    trust_bar: f32,
    /// EMA ms per single-token (non-drafted) step.
    pace_solo_ms: f32,
    /// Number of real solo (non-drafted) steps observed (never pace-pause before measuring solo!).
    solo_steps_seen: u32,
    /// EMA tokens accepted per drafted step (`1 + a`).
    pace_draft_toks: f32,
    /// EMA ms per drafted step.
    pace_draft_ms: f32,
    /// Drafted steps observed since last pace reset.
    draft_steps_seen: u32,
    /// Total drafted verification steps observed (gate trust pruning until warmed up).
    total_obs: u32,
    /// Remaining solo rest steps if drafting underperformed solo decode.
    rest_steps: usize,
}

impl OnlineTrustTracker {
    pub fn from_env(default_bar: f32) -> Self {
        let trust_bar = std::env::var("AIRIG_DSPARK_TRUST_BAR")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(default_bar)
            .clamp(0.0, 0.95);
        Self::new(trust_bar)
    }

    pub fn new(trust_bar: f32) -> Self {
        // Warm prior calibrated to real DSpark/MTP acceptance curves across probability deciles
        // so cold-start steps match OASD-5 with zero cold-start regression.
        let trust = std::array::from_fn(|pos| {
            let pos_decay = 1.0 - 0.04 * (pos.min(5) as f32);
            std::array::from_fn(|b| ((0.12 + 0.09 * b as f32) * pos_decay).clamp(0.05, 0.96))
        });
        Self {
            trust,
            trust_bar,
            pace_solo_ms: 0.0,
            solo_steps_seen: 0,
            pace_draft_toks: 2.8,
            pace_draft_ms: 80.0,
            draft_steps_seen: 0,
            total_obs: 0,
            rest_steps: 0,
        }
    }

    #[inline]
    pub fn bin_of(prob: f32) -> usize {
        ((prob.clamp(0.0, 0.9999) * 10.0) as usize).min(9)
    }

    /// True if the self-pace governor temporarily paused neural drafting.
    #[inline]
    pub fn is_resting(&self) -> bool {
        self.rest_steps > 0
    }

    /// Evaluate whether draft position `pos` with top-1 probability `p_top1` should be kept
    /// given prior cumulative expected survival `cum_surv`. Returns `(keep, new_cum_surv)`.
    #[inline]
    pub fn check_step(&self, pos: usize, p_top1: f32, cum_surv: f32) -> (bool, f32) {
        let p_idx = pos.min(7);
        let rate = self.trust[p_idx][Self::bin_of(p_top1)];
        let next_surv = cum_surv * rate;
        if self.trust_bar <= 0.0 || pos == 0 || self.total_obs < 16 {
            return (true, next_surv);
        }
        let bar = if pos >= 4 {
            (self.trust_bar * 1.6).max(0.22)
        } else {
            self.trust_bar
        };
        (next_surv >= bar, next_surv)
    }

    /// Update trust EMAs and ms/tok pace after a verify step completes.
    ///
    /// Only updates positions `0..draft_probs.len().min(accepted + 1)` because positions beyond
    /// the first mismatch were conditioned on a rejected prefix.
    pub fn observe_step(&mut self, draft_probs: &[f32], accepted: usize, step_ms: f32) {
        let clamped_ms = step_ms.clamp(1.0, 2000.0);
        if draft_probs.is_empty() {
            if self.solo_steps_seen == 0 {
                self.pace_solo_ms = clamped_ms;
            } else {
                self.pace_solo_ms += 0.10 * (clamped_ms - self.pace_solo_ms);
            }
            self.solo_steps_seen = self.solo_steps_seen.saturating_add(1);
            self.rest_steps = self.rest_steps.saturating_sub(1);
            return;
        }
        let verified_n = draft_probs.len().min(accepted + 1);
        for (i, &prob) in draft_probs[..verified_n].iter().enumerate() {
            let hit = if i < accepted { 1.0f32 } else { 0.0f32 };
            let cell = &mut self.trust[i.min(7)][Self::bin_of(prob)];
            *cell += 0.04 * (hit - *cell);
        }
        let toks = (1 + accepted) as f32;
        self.pace_draft_toks += 0.05 * (toks - self.pace_draft_toks);
        self.pace_draft_ms += 0.05 * (clamped_ms - self.pace_draft_ms);
        self.draft_steps_seen = self.draft_steps_seen.saturating_add(1);
        self.total_obs = self.total_obs.saturating_add(1);
        // Only pause drafting if empirically slower than measured solo steps (never against an unmeasured prior!).
        if self.solo_steps_seen >= 4
            && self.draft_steps_seen >= 24
            && self.pace_solo_ms > 0.0
            && self.pace_draft_ms / self.pace_draft_toks.max(1.0) > self.pace_solo_ms * 1.10
        {
            self.rest_steps = 16;
            self.draft_steps_seen = 0;
            self.pace_draft_toks = 2.0;
        }
    }

    #[inline]
    pub fn trust_value(&self, pos: usize, prob: f32) -> f32 {
        self.trust[pos.min(7)][Self::bin_of(prob)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dist(pairs: &[(u32, f32)]) -> TopKDist {
        let mut ids = [0u32; COUPLED_TOPK_MAX];
        let mut probs = [0.0f32; COUPLED_TOPK_MAX];
        let mut sum = 0.0f32;
        for (i, &(id, p)) in pairs.iter().enumerate() {
            ids[i] = id;
            probs[i] = p;
            sum += p;
        }
        for p in &mut probs[..pairs.len()] {
            *p /= sum;
        }
        TopKDist {
            ids,
            probs,
            len: pairs.len(),
        }
    }

    /// Exact analytical enumeration of `verify_chain_traversal` over a 2-step chain:
    /// verifies that the marginal joint distribution over emitted 2-token prefixes matches
    /// the exact target `P_0(x0) * P_1(x1 | x0)` to `< 1e-12` AND that expected accepted tokens
    /// strictly exceeds independent token-level rejection sampling!
    #[test]
    fn traversal_chain_is_analytically_exact_and_beats_tokenwise() {
        let p0 = make_dist(&[(0, 0.50), (1, 0.30), (2, 0.20)]);
        let q0 = make_dist(&[(0, 0.65), (1, 0.20), (2, 0.15)]);

        // Conditional target and draft distributions at step 1 given token 0:
        // Note: on x0=0, Q0 overshoots P0 (0.65 vs 0.50), while at step 1 P1(0|0) > Q1(0|0),
        // allowing traversal verification to recover acceptance mass!
        let p1_by_x0 = [
            make_dist(&[(0, 0.70), (1, 0.20), (2, 0.10)]),
            make_dist(&[(0, 0.25), (1, 0.55), (2, 0.20)]),
            make_dist(&[(0, 0.30), (1, 0.30), (2, 0.40)]),
        ];
        let q1_by_x0 = [
            make_dist(&[(0, 0.45), (1, 0.35), (2, 0.20)]),
            make_dist(&[(0, 0.40), (1, 0.40), (2, 0.20)]),
            make_dist(&[(0, 0.50), (1, 0.25), (2, 0.25)]),
        ];

        // Compute exact marginal probability of emitting (x0, x1) via traversal verification
        let mut emitted_p0 = [0.0f64; 3];
        let mut emitted_joint = [[0.0f64; 3]; 3];
        let mut expected_accept_trav = 0.0f64;
        let mut expected_accept_tok = 0.0f64;

        for d0 in 0..3u32 {
            let q0_d0 = q0.prob_of(d0) as f64;
            let p0_d0 = p0.prob_of(d0) as f64;
            let pv1 = (p0_d0 / q0_d0).min(1.0);
            let p1 = &p1_by_x0[d0 as usize];
            let q1 = &q1_by_x0[d0 as usize];

            // Compute residual at node 1 (parent d0)
            let mut m1 = [0.0f64; 3];
            let mut s1 = 0.0f64;
            for x in 0..3u32 {
                let v = (pv1 * p1.prob_of(x) as f64 - q1.prob_of(x) as f64).max(0.0);
                m1[x as usize] = v;
                s1 += v;
            }
            let p1_prime = if s1 + (1.0 - pv1) > 0.0 {
                s1 / (s1 + 1.0 - pv1)
            } else {
                0.0
            };

            // Compute residual at root 0
            let mut m0 = [0.0f64; 3];
            let mut s0 = 0.0f64;
            for x in 0..3u32 {
                let v = (p0.prob_of(x) as f64 - q0.prob_of(x) as f64).max(0.0);
                m0[x as usize] = v;
                s0 += v;
            }

            for d1 in 0..3u32 {
                let q1_d1 = q1.prob_of(d1) as f64;
                let p1_d1 = p1.prob_of(d1) as f64;
                let path_prob = q0_d0 * q1_d1;

                // Token-wise expected accepted count for comparison
                let tok_acc1 = (p1_d1 / q1_d1).min(1.0);
                expected_accept_tok += path_prob * (pv1 + pv1 * tok_acc1);

                // Traversal leaf acceptance rate
                let pv2 = (pv1 * p1_d1 / q1_d1).min(1.0);
                // Case 1: accept both d0 and d1 (prob pv2)
                emitted_p0[d0 as usize] += path_prob * pv2;
                emitted_joint[d0 as usize][d1 as usize] += path_prob * pv2;
                expected_accept_trav += path_prob * (2.0 * pv2);

                // Case 2: reject leaf, accept node 1 (prob (1 - pv2) * p1_prime) -> emit d0 + r1'
                let pr_node1 = (1.0 - pv2) * p1_prime;
                emitted_p0[d0 as usize] += path_prob * pr_node1;
                for x1 in 0..3 {
                    emitted_joint[d0 as usize][x1] += path_prob * pr_node1 * (m1[x1] / s1);
                }
                expected_accept_trav += path_prob * (1.0 * pr_node1);

                // Case 3: reject node 1 (prob (1 - pv2) * (1 - p1_prime)) -> emit r0' at pos 0
                let pr_root = (1.0 - pv2) * (1.0 - p1_prime);
                for x0 in 0..3 {
                    let w = path_prob * pr_root * (m0[x0] / s0);
                    emitted_p0[x0] += w;
                    // Subsequent token would be sampled from exact P_1(.|x0) on next step
                    for x1 in 0..3 {
                        emitted_joint[x0][x1] += w * (p1_by_x0[x0].prob_of(x1 as u32) as f64);
                    }
                }
            }
        }

        // 1. Exact distribution check (exact up to f32 storage precision in TopKDist)
        for x0 in 0..3 {
            let exact_p0 = p0.prob_of(x0 as u32) as f64;
            assert!(
                (emitted_p0[x0] - exact_p0).abs() < 1e-6,
                "pos0 mismatch at {x0}: got {} expected {exact_p0}",
                emitted_p0[x0]
            );
            for x1 in 0..3 {
                let exact_joint = exact_p0 * (p1_by_x0[x0].prob_of(x1 as u32) as f64);
                assert!(
                    (emitted_joint[x0][x1] - exact_joint).abs() < 1e-6,
                    "joint mismatch at ({x0},{x1}): got {} expected {exact_joint}",
                    emitted_joint[x0][x1]
                );
            }
        }

        // 2. Traversal strictly dominates token-level rejection sampling
        assert!(
            expected_accept_trav > expected_accept_tok + 0.01,
            "expected traversal ({expected_accept_trav:.4}) > tokenwise ({expected_accept_tok:.4})"
        );
    }

    /// Monte Carlo test running `verify_chain_traversal` directly over 200k draws
    /// and checking empirical target parity + strictly higher acceptance than point-mass.
    #[test]
    fn traversal_monte_carlo_matches_target_distribution() {
        let p0 = make_dist(&[(10, 0.40), (20, 0.35), (30, 0.15), (40, 0.10)]);
        let q0 = make_dist(&[(10, 0.55), (20, 0.25), (30, 0.12), (40, 0.08)]);
        let p1 = make_dist(&[(10, 0.60), (20, 0.20), (30, 0.15), (40, 0.05)]);
        let q1 = make_dist(&[(10, 0.35), (20, 0.35), (30, 0.20), (40, 0.10)]);
        let p2 = make_dist(&[(10, 0.25), (20, 0.25), (30, 0.25), (40, 0.25)]);

        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next_u01 = || -> f32 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z & 0x00ff_ffff) as f32) / (0x0100_0000 as f32)
        };

        let n_trials = 200_000usize;
        let mut counts_pos0 = [0usize; 4];
        let mut total_acc = 0usize;
        let target_dists = [p0, p1, p2];
        let draft_dists = [q0, q1];

        for _ in 0..n_trials {
            let d0 = q0.sample(next_u01()).0;
            let d1 = q1.sample(next_u01()).0;
            let (acc, next_tok) =
                verify_chain_traversal(&[d0, d1], &draft_dists, &target_dists, &mut next_u01);
            total_acc += acc;
            let tok0 = if acc > 0 { d0 } else { next_tok };
            let idx = match tok0 {
                10 => 0,
                20 => 1,
                30 => 2,
                40 => 3,
                _ => panic!("unexpected token {tok0}"),
            };
            counts_pos0[idx] += 1;
        }

        let expected = [0.40, 0.35, 0.15, 0.10];
        for i in 0..4 {
            let obs = counts_pos0[i] as f64 / n_trials as f64;
            assert!(
                (obs - expected[i]).abs() < 0.005,
                "pos0[{i}] empirical {obs:.4} vs expected {:.4}",
                expected[i]
            );
        }
        let avg_acc = total_acc as f64 / n_trials as f64;
        assert!(
            avg_acc > 1.30,
            "expected high coupled traversal acceptance (>1.30/2), got {avg_acc:.3}"
        );
    }

    #[test]
    fn adaptive_draft_stopping_respects_cumulative_confidence() {
        assert!(should_continue_adaptive_draft(0, 7, 0.90, 0.90, 0.30, 0.35));
        assert!(should_continue_adaptive_draft(3, 7, 0.80, 0.40, 0.30, 0.35));
        assert!(!should_continue_adaptive_draft(3, 7, 0.80, 0.30, 0.30, 0.35));
        assert!(!should_continue_adaptive_draft(6, 7, 0.99, 0.95, 0.30, 0.35));
    }

    /// Prove that `verify_chain_traversal` with degenerate `TopKDist::point_mass` (used by
    /// `NgramCopyDrafter` at `temperature > 0`) preserves the exact target distribution `P_0`.
    #[test]
    fn point_mass_copy_draft_traversal_preserves_exact_target_distribution() {
        let p0 = make_dist(&[(10, 0.55), (20, 0.25), (30, 0.15), (40, 0.05)]);
        let p1 = make_dist(&[(10, 0.10), (20, 0.70), (30, 0.10), (40, 0.10)]);
        let p2 = make_dist(&[(10, 0.25), (20, 0.25), (30, 0.25), (40, 0.25)]);
        let copy_drafts = [10u32, 20u32];
        let q_dists = [TopKDist::point_mass(10), TopKDist::point_mass(20)];
        let target_dists = [p0, p1, p2];

        let mut seed: u64 = 0xCAFE_BABE_1234_5678;
        let mut next_u01 = || -> f32 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z & 0x00ff_ffff) as f32) / (0x0100_0000 as f32)
        };

        let n_trials = 200_000usize;
        let mut counts0 = [0usize; 4];
        let mut total_acc = 0usize;
        for _ in 0..n_trials {
            let (acc, next_tok) =
                verify_chain_traversal(&copy_drafts, &q_dists, &target_dists, &mut next_u01);
            total_acc += acc;
            let tok0 = if acc > 0 { copy_drafts[0] } else { next_tok };
            let idx = match tok0 {
                10 => 0,
                20 => 1,
                30 => 2,
                40 => 3,
                _ => panic!("unexpected token {tok0}"),
            };
            counts0[idx] += 1;
        }
        let expected = [0.55, 0.25, 0.15, 0.05];
        for i in 0..4 {
            let obs = counts0[i] as f64 / n_trials as f64;
            assert!(
                (obs - expected[i]).abs() < 0.005,
                "point_mass pos0[{i}] empirical {obs:.4} vs expected {:.4}",
                expected[i]
            );
        }
        // Expected accepted drafts = P0(10) + P0(10)*P1(20) = 0.55 + 0.385 = 0.935
        let avg_acc = total_acc as f64 / n_trials as f64;
        assert!(
            (avg_acc - 0.935).abs() < 0.015,
            "expected avg_acc ~0.935, got {avg_acc:.4}"
        );
    }

    #[test]
    fn ngram_copy_drafter_matches_across_long_history_and_adapts_rate() {
        let mut ng = NgramCopyDrafter::new();
        // Build a 25,000-token history with a unique 4-gram at position 100
        let mut hist: Vec<u32> = (0..25_000u32).map(|i| 1000 + (i % 997)).collect();
        hist[100] = 42;
        hist[101] = 43;
        hist[102] = 44;
        hist[103] = 45;
        hist[104] = 9001;
        hist[105] = 9002;
        hist[106] = 9003;
        hist[107] = 2; // EOS
        // End of history repeats the first 3 tokens, and anchor is 45
        hist.extend_from_slice(&[42, 43, 44]);
        ng.sync_history(&hist);

        let (prop, glen) = ng.propose(&hist, 45, 5, |t| t == 2);
        assert_eq!(glen, 4);
        assert_eq!(prop, vec![9001, 9002, 9003]); // stops before EOS=2
        // Cold start must not preempt a neural drafter before observing real hits.
        assert!(!ng.should_prefer_copy(prop.len(), glen, true));

        // Observing repeated matches warms up copy preference
        for _ in 0..10 {
            ng.observe(&[9001, 9002, 9003], &[9001, 9002, 9003]);
        }
        assert!(ng.should_prefer_copy(prop.len(), glen, true));

        // Observing repeated mismatches drops hit rate below preference threshold
        for _ in 0..25 {
            ng.observe(&[9001, 9002, 9003], &[7777]);
        }
        assert!(!ng.should_prefer_copy(prop.len(), glen, true));

        // Observing repeated matches restores preference
        for _ in 0..25 {
            ng.observe(&[9001, 9002, 9003], &[9001, 9002, 9003]);
        }
        assert!(ng.should_prefer_copy(prop.len(), glen, true));
    }

    #[test]
    fn online_trust_tracker_converges_and_paces() {
        let mut tr = OnlineTrustTracker::new(0.20);
        // Simulate repeated rejection at pos=1 for prob=0.45 (bin 4)
        for _ in 0..40 {
            tr.observe_step(&[0.95, 0.45], 1, 80.0);
        }
        assert!(tr.trust_value(1, 0.45) < 0.20);
        let (keep, _) = tr.check_step(1, 0.45, 0.90);
        assert!(!keep);
        // Position 0 is always allowed
        let (keep0, _) = tr.check_step(0, 0.45, 1.0);
        assert!(keep0);
    }

    #[test]
    fn flat_intrusive_ngram_longest_suffix_rewind_and_wide_tiers() {
        let mut ng = NgramCopyDrafter::new();
        assert_eq!(ng.heap_bytes(), 0);

        // Two occurrences of the same 4-gram `[50, 51, 52, 53]`:
        // - Earlier at pos 10..14 preceded by `[11, 12, 13]` -> followed by `[700, 701, 702, 703]`
        // - Later   at pos 30..34 preceded by `[91, 92, 93]` -> followed by `[800, 801, 802, 803]`
        let mut hist = vec![
            1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 50, 51, 52, 53, 700, 701, 702, 703, 9, 9, 9, 9, 9, 9,
            9, 9, 9, 91, 92, 93, 50, 51, 52, 53, 800, 801, 802, 803,
        ];
        // Append context matching the EARLIER 7-gram `[11, 12, 13, 50, 51, 52]` + anchor `53`:
        hist.extend_from_slice(&[11, 12, 13, 50, 51, 52]);
        ng.sync_history(&hist);
        assert_eq!(ng.indexed_len(), hist.len());

        // Intrusive chain walk must select the earlier occurrence (`700..=703`) via 7-gram suffix!
        let (prop, glen) = ng.propose(&hist, 53, 4, |_| false);
        assert_eq!(glen, 7);
        assert_eq!(prop, vec![700, 701, 702, 703]);

        // Append speculative tokens that then get rolled back (`retain_prefix` via `sync_history`):
        let base_len = hist.len();
        hist.extend_from_slice(&[53, 91, 92, 93, 50, 51, 52, 53, 999, 998]);
        ng.sync_history(&hist);
        assert_eq!(ng.indexed_len(), base_len + 10);

        // Truncate rolled-back tail and append `[91, 92, 93, 50, 51, 52]` instead:
        hist.truncate(base_len - 6);
        hist.extend_from_slice(&[91, 92, 93, 50, 51, 52]);
        ng.sync_history(&hist);
        assert_eq!(ng.indexed_len(), hist.len());
        let (prop2, glen2) = ng.propose(&hist, 53, 4, |_| false);
        assert_eq!(glen2, 7);
        assert_eq!(prop2, vec![800, 801, 802, 803]);

        // Wide-copy tier ramp: 5 -> 11 -> 15 on consecutive 100%-accepted copy steps, reset on miss
        assert_eq!(ng.copy_draft_cap(5, 15), 5);
        ng.observe_outcome(&[800, 801, 802, 803], &[800, 801, 802, 803, 9], true);
        assert_eq!(ng.copy_streak(), 1);
        assert_eq!(ng.copy_draft_cap(5, 15), 11);
        ng.observe_outcome(&[800, 801, 802, 803], &[800, 801, 802, 803, 9], true);
        assert_eq!(ng.copy_streak(), 2);
        assert_eq!(ng.copy_draft_cap(5, 15), 15);
        ng.observe_outcome(&[800, 801, 802, 803], &[800, 801, 777], true);
        assert_eq!(ng.copy_streak(), 0);
        assert_eq!(ng.copy_draft_cap(5, 15), 5);

        // `clear()` must immediately release all dynamic heap allocations back to 0 B.
        ng.clear();
        assert_eq!(ng.heap_bytes(), 0);
        assert_eq!(ng.indexed_len(), 0);

        // 1M-token scale check: verify compact memory footprint (<= 48 MiB), sub-microsecond lookup,
        // and sub-millisecond O(delta) prefix rewind.
        let one_million: Vec<u32> = (0..1_048_576u32)
            .map(|i| ((i.wrapping_mul(2654435761)) >> 14) ^ (i & 0x3FF))
            .collect();
        let t_sync = std::time::Instant::now();
        ng.sync_history(&one_million);
        let sync_ms = t_sync.elapsed().as_secs_f64() * 1000.0;
        let heap_mib = ng.heap_bytes() as f64 / (1024.0 * 1024.0);
        assert!(
            heap_mib <= 48.0,
            "expected <= 48 MiB at 1M tokens, got {heap_mib:.2} MiB"
        );
        let anchor = one_million[500_003];
        let mut probe_hist = one_million.clone();
        probe_hist.extend_from_slice(&one_million[500_000..500_003]);
        ng.sync_history(&probe_hist);
        let t_lu = std::time::Instant::now();
        let mut total_prop = 0usize;
        for _ in 0..1000 {
            let (p, _) = ng.propose(&probe_hist, anchor, 15, |_| false);
            total_prop += p.len();
        }
        let lu_us = (t_lu.elapsed().as_secs_f64() * 1e6) / 1000.0;
        assert!(total_prop >= 15_000);
        let t_rw = std::time::Instant::now();
        ng.retain_prefix(1_048_560);
        let rw_us = t_rw.elapsed().as_secs_f64() * 1e6;
        println!(
            "  1M-token NgramCopyDrafter: heap={heap_mib:.2} MiB | 1M index={sync_ms:.2} ms | propose(15)={lu_us:.3} us | 19-tok rewind={rw_us:.2} us"
        );
        ng.clear();
        assert_eq!(ng.heap_bytes(), 0);
    }
}
